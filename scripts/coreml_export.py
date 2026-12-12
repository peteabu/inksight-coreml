"""Convert InkSight (PyTorch port) to two Core ML models.

  InkSightEncoder.mlpackage  image [1,3,224,224] in [-1,1]  ->  crossK, crossV [12,12,222,64]
  InkSightDecoder.mlpackage  stateful (self-attention KV cache), one token per call:
        inputs  token [1,1] int32 (trimmed-vocab id), mask [1,end] (only its length matters: end = pos+1),
                crossK, crossV
        output  logits [1, V'] over the trimmed vocabulary

fp16-safety changes (exact up to rounding):
  * residual streams scaled down (encoder x1/4, decoder x1/16): embeddings and every
    projection that writes to the stream are scaled; RMSNorm is scale invariant.
  * RMSNorm computed as y = x / max|x|, then y * rsqrt(mean(y^2)), so x^2 never overflows.
"""
import json, os, re, sys, argparse
import numpy as np
import torch
import torch.nn as nn
sys.path.insert(0, os.path.dirname(__file__))
import inksight_torch as it

ROOT = os.path.expanduser(os.environ.get('INKSIGHT_WORK', '~/inksight-work'))
MAXLEN = 1024
ENC_SCALE, DEC_SCALE = 0.25, 1.0 / 16


def rms_safe(x, w):
    m = x.abs().amax(-1, keepdim=True).clamp(min=1e-4)
    y = x / m
    return y * torch.rsqrt((y * y).mean(-1, keepdim=True)) * w


def keep_ids():
    import sentencepiece as spm
    sp = spm.SentencePieceProcessor(model_file=f'{ROOT}/port/spm.model')
    ok = re.compile(r"[▁\x20-\x7e -ɏḀ-ỿ‘-‟…€]*")
    ids = [i for i in range(sp.get_piece_size())
           if ok.fullmatch(sp.id_to_piece(i)) and not sp.id_to_piece(i).startswith('▁<ink_token')]
    ids += list(range(it.INK0, it.INK0 + 451))
    ids = sorted(set(ids) | {0, 1, 2})
    pieces = [sp.id_to_piece(i) for i in ids]
    return ids, pieces


class Encoder(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m
        with torch.no_grad():
            self.register_buffer('txt', m.embed(torch.tensor([it.PROMPT_RECOGNIZE])) * ENC_SCALE)
        T = it.N_IMG + len(it.PROMPT_RECOGNIZE)
        pos = torch.arange(T)
        buckets = it.t5_bucket(pos[None, :] - pos[:, None], True)
        mod = torch.tensor([it.IMG_MOD] * it.N_IMG + [it.TXT_MOD] * len(it.PROMPT_RECOGNIZE))
        same = (mod[:, None] == mod[None, :]).float()
        pair = mod[None, :] + 16 * mod[:, None]
        with torch.no_grad():  # per-layer bias is input independent: bake it in
            self.register_buffer('bias', torch.stack(
                [l.relpos[:, buckets] * same + l.mm[:, pair] for l in m.enc]))  # [L,H,T,T]

    def forward(self, img):
        m = self.m
        x = torch.cat([m.img_proj(m.vit(img)) * ENC_SCALE, self.txt], 1)
        for i, l in enumerate(m.enc):
            h = rms_safe(x, l.ln_attn)
            x = x + l.attn(h, h, self.bias[i]) * ENC_SCALE
            x = x + l.mlp.wo(it.gelu_tanh(l.mlp.wi0(h2 := rms_safe(x, l.ln_mlp))) * l.mlp.wi1(h2) * ENC_SCALE)
        enc = rms_safe(x, m.enc_norm)
        ks = torch.stack([l.cross.heads(l.cross.k(enc))[0] for l in m.dec])  # [L,H,T,HD]
        vs = torch.stack([l.cross.heads(l.cross.v(enc))[0] for l in m.dec])
        return ks, vs


class Decoder(nn.Module):
    def __init__(self, m, ids):
        super().__init__()
        self.m = m
        L, H, HD = it.L, it.H, it.HD
        idx = torch.tensor(ids)
        with torch.no_grad():
            self.embed = nn.Embedding(len(ids), it.D)
            self.embed.weight.copy_(m.embed.weight[idx] * DEC_SCALE)
            self.logits = nn.Linear(it.D, len(ids), bias=False)
            self.logits.weight.copy_(m.logits.weight[idx])
            dist = torch.arange(MAXLEN)
            b = it.t5_bucket(-dist, False)  # key - query = -distance
            self.register_buffer('reltab', torch.stack([l.relpos[:, b] for l in m.dec]))  # [L,H,MAXLEN] by distance
        self.register_buffer('kcache', torch.zeros(L, H, MAXLEN, HD, dtype=torch.float16))
        self.register_buffer('vcache', torch.zeros(L, H, MAXLEN, HD, dtype=torch.float16))

    def forward(self, token, mask, crossK, crossV):
        m = self.m
        end = mask.shape[-1]
        begin = end - 1
        x = self.embed(token)  # [1,1,D]
        dist = (begin - torch.arange(end))  # [end]
        for i, l in enumerate(m.dec):
            a = l.self_attn
            h = rms_safe(x, l.ln_self)
            q, k, v = a.heads(a.q(h)), a.heads(a.k(h)), a.heads(a.v(h))  # [1,H,1,HD]
            self.kcache[i:i + 1, :, begin:end, :] = k.half()
            self.vcache[i:i + 1, :, begin:end, :] = v.half()
            K = self.kcache[i:i + 1, :, :end, :].float()
            V = self.vcache[i:i + 1, :, :end, :].float()
            bias = self.reltab[i][:, dist][None, :, None, :]  # [1,H,1,end]
            w = torch.softmax(q @ K.transpose(-1, -2) + bias, -1) @ V
            x = x + a.o(w.transpose(1, 2).reshape(1, 1, it.D)) * DEC_SCALE
            h = rms_safe(x, l.ln_cross)
            c = l.cross
            w = torch.softmax(c.heads(c.q(h)) @ crossK[i:i + 1].transpose(-1, -2), -1) @ crossV[i:i + 1]
            x = x + c.o(w.transpose(1, 2).reshape(1, 1, it.D)) * DEC_SCALE
            h = rms_safe(x, l.ln_mlp)
            x = x + l.mlp.wo(it.gelu_tanh(l.mlp.wi0(h)) * l.mlp.wi1(h) * DEC_SCALE)
        return self.logits(rms_safe(x, m.dec_norm))[0]


class DecoderFixed(Decoder):
    """Fixed shapes: attends over the whole cache with an additive mask; writes at `pos` (tensor).
    One state per layer and K/V (k0..k11, v0..v11, each [H, MAXLEN, HD]) so the write is an
    index_put directly on the state buffer, which coremltools turns into an in-place slice update."""

    def __init__(self, m, ids):
        super().__init__(m, ids)
        del self.kcache, self.vcache
        for i in range(it.L):
            self.register_buffer(f'k{i}', torch.zeros(it.H, MAXLEN, it.HD))
            self.register_buffer(f'v{i}', torch.zeros(it.H, MAXLEN, it.HD))

    def forward(self, token, pos, crossK, crossV):
        m = self.m
        x = self.embed(token)  # [1,1,D]
        ar = torch.arange(MAXLEN)
        dist = (pos - ar).clamp(min=0)                       # [MAXLEN]
        mask = (ar > pos).float() * -30000.0                 # future slots
        for i, l in enumerate(m.dec):
            a = l.self_attn
            h = rms_safe(x, l.ln_self)
            q, k, v = a.heads(a.q(h)), a.heads(a.k(h)), a.heads(a.v(h))  # [1,H,1,HD]
            kb, vb = getattr(self, f'k{i}'), getattr(self, f'v{i}')
            # Written as a raw index_put_ on the buffer itself (no slice view) so coremltools
            # emits slice_update + coreml_update_state.
            torch.ops.aten.index_put_(kb, [None, pos], k[0])
            torch.ops.aten.index_put_(vb, [None, pos], v[0])
            K = kb[None]; V = vb[None]
            bias = self.reltab[i][:, dist][None, :, None, :] + mask
            w = torch.softmax(q @ K.transpose(-1, -2) + bias, -1) @ V
            x = x + a.o(w.transpose(1, 2).reshape(1, 1, it.D)) * DEC_SCALE
            h = rms_safe(x, l.ln_cross)
            c = l.cross
            w = torch.softmax(c.heads(c.q(h)) @ crossK[i:i + 1].transpose(-1, -2), -1) @ crossV[i:i + 1]
            x = x + c.o(w.transpose(1, 2).reshape(1, 1, it.D)) * DEC_SCALE
            h = rms_safe(x, l.ln_mlp)
            x = x + l.mlp.wo(it.gelu_tanh(l.mlp.wi0(h)) * l.mlp.wi1(h) * DEC_SCALE)
        return self.logits(rms_safe(x, m.dec_norm))[0]


class DecoderANE(Decoder):
    """Every op on the Neural Engine: no state, no gathers, no dynamic indexing.
    The app keeps the self-attention cache and passes it in each step:
      x      [1,1,D]            token embedding (already scaled), looked up by the app (embed.bin)
      kc     [L,H,HD,MAXLEN]    keys, transposed so scores need no transpose; slots >= pos unused
      vc     [L,H,MAXLEN,HD]    values
      bias   [L,H,1,MAXLEN+1]   relative-position bias + mask for the cache slots; last column = self
    and gets back the new key/value for this position (knew/vnew [L,H,1,HD]) to write at pos."""

    def forward(self, x, kc, vc, bias, crossK, crossV):
        m = self.m
        ks, vs = [], []
        for i, l in enumerate(m.dec):
            a = l.self_attn
            h = rms_safe(x, l.ln_self)
            q, k, v = a.heads(a.q(h)), a.heads(a.k(h)), a.heads(a.v(h))  # [1,H,1,HD]
            ks.append(k[0]); vs.append(v[0])
            sc = q @ kc[i:i + 1]                                          # [1,H,1,MAXLEN]
            ss = (q * k).sum(-1, keepdim=True)                            # [1,H,1,1]
            p = torch.softmax(torch.cat([sc, ss], -1) + bias[i:i + 1], -1)
            w = p[..., :MAXLEN] @ vc[i:i + 1] + p[..., MAXLEN:] * v
            x = x + a.o(w.transpose(1, 2).reshape(1, 1, it.D)) * DEC_SCALE
            h = rms_safe(x, l.ln_cross)
            c = l.cross
            w = torch.softmax(c.heads(c.q(h)) @ crossK[i:i + 1].transpose(-1, -2), -1) @ crossV[i:i + 1]
            x = x + c.o(w.transpose(1, 2).reshape(1, 1, it.D)) * DEC_SCALE
            h = rms_safe(x, l.ln_mlp)
            x = x + l.mlp.wo(it.gelu_tanh(l.mlp.wi0(h)) * l.mlp.wi1(h) * DEC_SCALE)
        return self.logits(rms_safe(x, m.dec_norm))[0], torch.stack(ks), torch.stack(vs)


def main():
    import coremltools as ct
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=f'{ROOT}/coreml')
    ap.add_argument('--only', default='both')
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    m = it.load(f'{ROOT}/port/weights_f32.npz')
    ids, pieces = keep_ids()
    print('trimmed vocab', len(ids))
    json.dump({'ids': ids, 'pieces': pieces, 'ink0': it.INK0, 'eos': 1, 'bos': 0,
               'maxlen': MAXLEN, 'enc_len': it.N_IMG + len(it.PROMPT_RECOGNIZE)},
              open(f'{args.out}/vocab.json', 'w'), ensure_ascii=False)
    T = it.N_IMG + len(it.PROMPT_RECOGNIZE)

    if args.only in ('both', 'enc'):
        enc = Encoder(m).eval()
        ex = torch.zeros(1, 3, 224, 224)
        tr = torch.jit.trace(enc, ex)
        ml = ct.convert(tr, inputs=[ct.TensorType('image', shape=ex.shape, dtype=np.float16)],
                        outputs=[ct.TensorType('crossK', dtype=np.float16), ct.TensorType('crossV', dtype=np.float16)],
                        minimum_deployment_target=ct.target.iOS18, compute_precision=ct.precision.FLOAT16)
        ml.save(f'{args.out}/InkSightEncoder.mlpackage')
        print('encoder saved')

    if args.only == 'decfixed':
        dec = DecoderFixed(m, ids).eval()
        tok = torch.zeros(1, 1, dtype=torch.int32); pos = torch.tensor([3], dtype=torch.int32)
        cK = torch.zeros(it.L, it.H, T, it.HD); cV = torch.zeros(it.L, it.H, T, it.HD)
        tr = torch.jit.trace(dec, (tok, pos, cK, cV))
        ml = ct.convert(tr,
                        inputs=[ct.TensorType('token', shape=(1, 1), dtype=np.int32),
                                ct.TensorType('pos', shape=(1,), dtype=np.int32),
                                ct.TensorType('crossK', shape=cK.shape, dtype=np.float16),
                                ct.TensorType('crossV', shape=cV.shape, dtype=np.float16)],
                        outputs=[ct.TensorType('logits', dtype=np.float16)],
                        states=[ct.StateType(wrapped_type=ct.TensorType(shape=(it.H, MAXLEN, it.HD), dtype=np.float16), name=f'{kv}{i}')
                                for kv in 'kv' for i in range(it.L)],
                        minimum_deployment_target=ct.target.iOS18, compute_precision=ct.precision.FLOAT16)
        ml.save(f'{args.out}/InkSightDecoder.mlpackage')
        print('fixed decoder saved')

    if args.only == 'decane':
        dec = DecoderANE(m, ids).eval()
        L, H, HD = it.L, it.H, it.HD
        ex = (torch.zeros(1, 1, it.D), torch.zeros(L, H, HD, MAXLEN), torch.zeros(L, H, MAXLEN, HD),
              torch.zeros(L, H, 1, MAXLEN + 1), torch.zeros(L, H, T, HD), torch.zeros(L, H, T, HD))
        tr = torch.jit.trace(dec, ex)
        names = ['x', 'kc', 'vc', 'bias', 'crossK', 'crossV']
        ml = ct.convert(tr, inputs=[ct.TensorType(n, shape=e.shape, dtype=np.float16) for n, e in zip(names, ex)],
                        outputs=[ct.TensorType(n, dtype=np.float16) for n in ('logits', 'knew', 'vnew')],
                        minimum_deployment_target=ct.target.iOS18, compute_precision=ct.precision.FLOAT16)
        ml.save(f'{args.out}/InkSightDecoder.mlpackage')
        # Tables the app needs: scaled embeddings and the relative-position bias by distance.
        dec.embed.weight.detach().numpy().astype(np.float16).tofile(f'{args.out}/embed.bin')
        dec.reltab.detach().numpy().astype(np.float16).tofile(f'{args.out}/reltab.bin')   # [L,H,MAXLEN]
        v = json.load(open(f'{args.out}/vocab.json'))
        v.update({'decoder': 'ane', 'layers': L, 'heads': H, 'head_dim': HD, 'dim': it.D})
        json.dump(v, open(f'{args.out}/vocab.json', 'w'), ensure_ascii=False)
        print('ANE decoder saved')

    if args.only in ('both', 'dec'):
        dec = Decoder(m, ids).eval()
        tok = torch.zeros(1, 1, dtype=torch.int32)
        mask = torch.zeros(1, 5)
        cK = torch.zeros(it.L, it.H, T, it.HD); cV = torch.zeros(it.L, it.H, T, it.HD)
        tr = torch.jit.trace(dec, (tok, mask, cK, cV))
        end = ct.RangeDim(lower_bound=1, upper_bound=MAXLEN, default=1)
        ml = ct.convert(tr,
                        inputs=[ct.TensorType('token', shape=(1, 1), dtype=np.int32),
                                ct.TensorType('mask', shape=(1, end), dtype=np.float16),
                                ct.TensorType('crossK', shape=cK.shape, dtype=np.float16),
                                ct.TensorType('crossV', shape=cV.shape, dtype=np.float16)],
                        outputs=[ct.TensorType('logits', dtype=np.float16)],
                        states=[ct.StateType(wrapped_type=ct.TensorType(shape=dec.kcache.shape, dtype=np.float16), name='kcache'),
                                ct.StateType(wrapped_type=ct.TensorType(shape=dec.vcache.shape, dtype=np.float16), name='vcache')],
                        minimum_deployment_target=ct.target.iOS18, compute_precision=ct.precision.FLOAT16)
        ml.save(f'{args.out}/InkSightDecoder.mlpackage')
        print('decoder saved')


if __name__ == '__main__':
    main()
