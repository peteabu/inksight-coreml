"""InkSight-Small-p rebuilt in PyTorch.

Architecture read from the jax2tf SavedModel graph:
  ViT-B/16 (cls token, 197 tokens, LayerNorm, tanh-GELU) -> dense 768x768 (no bias)
  concat [image 197, text tokens] -> mT5-style encoder (RMSNorm, gated tanh-GELU,
  per-layer relative position bias + per-layer "multimodal" bias by modality pair)
  -> T5 decoder (per-layer causal relpos bias, cross attention) -> untied logits.
No 1/sqrt(d) scaling in T5 attention; ViT attention is scaled.
"""
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

D, H, HD, L = 768, 12, 64, 12
VOCAB = 31828
IMG_MOD, TXT_MOD = 2, 3      # modality ids used by the multimodal bias
N_IMG = 197
EOS = 1
INK0 = 19815                 # <ink_token_0>
# "Recognize and derender." as tokenised by the model's own preprocessing (ends with EOS=1).
PROMPT_RECOGNIZE = [259, 364, 265, 286, 268, 294, 271, 266, 306, 265, 259, 262, 271, 279,
                    259, 279, 265, 280, 265, 271, 279, 265, 280, 260, 1]


def gelu_tanh(x):
    return F.gelu(x, approximate='tanh')


def rms(x, w, eps=1e-6):
    v = x.pow(2).mean(-1, keepdim=True)
    return x * torch.rsqrt(v + eps) * w


def t5_bucket(rel, bidirectional, num_buckets=32, max_distance=128):
    """rel = key_pos - query_pos (int tensor)."""
    n = -rel
    ret = torch.zeros_like(n)
    if bidirectional:
        num_buckets //= 2
        ret = ret + (n < 0).long() * num_buckets
        n = n.abs()
    else:
        n = n.clamp(min=0)
    max_exact = num_buckets // 2
    is_small = n < max_exact
    large = max_exact + (torch.log(n.float() / max_exact + np.finfo(np.float32).eps)
                         / math.log(max_distance / max_exact) * (num_buckets - max_exact)).long()
    large = large.clamp(max=num_buckets - 1)
    return ret + torch.where(is_small, n, large)


class ViTBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln0 = nn.LayerNorm(D, eps=1e-6); self.ln1 = nn.LayerNorm(D, eps=1e-6)
        self.q = nn.Linear(D, D); self.k = nn.Linear(D, D); self.v = nn.Linear(D, D); self.o = nn.Linear(D, D)
        self.fc1 = nn.Linear(D, 3072); self.fc2 = nn.Linear(3072, D)

    def forward(self, x):
        B, T, _ = x.shape
        h = self.ln0(x)
        q = self.q(h).view(B, T, H, HD).transpose(1, 2)
        k = self.k(h).view(B, T, H, HD).transpose(1, 2)
        v = self.v(h).view(B, T, H, HD).transpose(1, 2)
        a = torch.softmax(q @ k.transpose(-1, -2) / math.sqrt(HD), -1) @ v
        x = x + self.o(a.transpose(1, 2).reshape(B, T, D))
        return x + self.fc2(gelu_tanh(self.fc1(self.ln1(x))))


class ViT(nn.Module):
    def __init__(self):
        super().__init__()
        self.patch = nn.Conv2d(3, D, 16, 16)
        self.cls = nn.Parameter(torch.zeros(1, 1, D)); self.pos = nn.Parameter(torch.zeros(1, N_IMG, D))
        self.blocks = nn.ModuleList([ViTBlock() for _ in range(L)])
        self.norm = nn.LayerNorm(D, eps=1e-6)

    def forward(self, img):  # img: [B,3,224,224] in [-1,1]
        x = self.patch(img).flatten(2).transpose(1, 2)
        x = torch.cat([self.cls.expand(x.shape[0], -1, -1), x], 1) + self.pos
        for b in self.blocks:
            x = b(x)
        return self.norm(x)


class Attn(nn.Module):
    def __init__(self):
        super().__init__()
        self.q = nn.Linear(D, D, bias=False); self.k = nn.Linear(D, D, bias=False)
        self.v = nn.Linear(D, D, bias=False); self.o = nn.Linear(D, D, bias=False)

    def heads(self, x):
        B, T, _ = x.shape
        return x.view(B, T, H, HD).transpose(1, 2)

    def forward(self, x, kv, bias):
        q = self.heads(self.q(x)); k = self.heads(self.k(kv)); v = self.heads(self.v(kv))
        a = torch.softmax(q @ k.transpose(-1, -2) + bias, -1) @ v
        B, _, T, _ = a.shape
        return self.o(a.transpose(1, 2).reshape(B, T, D))


class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.wi0 = nn.Linear(D, 2048, bias=False); self.wi1 = nn.Linear(D, 2048, bias=False)
        self.wo = nn.Linear(2048, D, bias=False)

    def forward(self, x):
        return self.wo(gelu_tanh(self.wi0(x)) * self.wi1(x))


class EncLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln_attn = nn.Parameter(torch.ones(D)); self.ln_mlp = nn.Parameter(torch.ones(D))
        self.attn = Attn(); self.mlp = MLP()
        self.relpos = nn.Parameter(torch.zeros(H, 32)); self.mm = nn.Parameter(torch.zeros(H, 256))

    def forward(self, x, buckets, same_mod, mod_pair, mask):
        # buckets/same_mod/mod_pair: [T,T]
        bias = self.relpos[:, buckets] * same_mod + self.mm[:, mod_pair] + mask
        x = x + self.attn(rms(x, self.ln_attn), rms(x, self.ln_attn), bias)
        return x + self.mlp(rms(x, self.ln_mlp))


class DecLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln_self = nn.Parameter(torch.ones(D)); self.ln_cross = nn.Parameter(torch.ones(D))
        self.ln_mlp = nn.Parameter(torch.ones(D))
        self.self_attn = Attn(); self.cross = Attn(); self.mlp = MLP()
        self.relpos = nn.Parameter(torch.zeros(H, 32))


class InkSight(nn.Module):
    def __init__(self):
        super().__init__()
        self.vit = ViT()
        self.img_proj = nn.Linear(D, D, bias=False)
        self.embed = nn.Embedding(VOCAB, D)
        self.enc = nn.ModuleList([EncLayer() for _ in range(L)])
        self.enc_norm = nn.Parameter(torch.ones(D))
        self.dec = nn.ModuleList([DecLayer() for _ in range(L)])
        self.dec_norm = nn.Parameter(torch.ones(D))
        self.logits = nn.Linear(D, VOCAB, bias=False)

    # ---------------- encoder ----------------
    def encode(self, img, text_tokens):
        """img [1,3,224,224] in [-1,1]; text_tokens: list of ints (no padding)."""
        v = self.img_proj(self.vit(img))
        t = self.embed(torch.tensor([text_tokens]))
        x = torch.cat([v, t], 1)
        T = x.shape[1]
        pos = torch.arange(T)
        buckets = t5_bucket(pos[None, :] - pos[:, None], True)
        mod = torch.tensor([IMG_MOD] * N_IMG + [TXT_MOD] * len(text_tokens))
        same = (mod[:, None] == mod[None, :]).float()
        pair = mod[None, :] + 16 * mod[:, None]
        for layer in self.enc:
            x = layer(x, buckets, same, pair, 0.0)
        return rms(x, self.enc_norm)

    # ---------------- decoder (full sequence, for parity) ----------------
    def decode_full(self, enc, tokens):
        x = self.embed(torch.tensor([tokens]))
        T = x.shape[1]
        pos = torch.arange(T)
        buckets = t5_bucket(pos[None, :] - pos[:, None], False)
        causal = torch.full((T, T), -1e10).triu(1)
        for l in self.dec:
            h = rms(x, l.ln_self)
            x = x + l.self_attn(h, h, l.relpos[:, buckets] + causal)
            x = x + l.cross(rms(x, l.ln_cross), enc, 0.0)
            x = x + l.mlp(rms(x, l.ln_mlp))
        return self.logits(rms(x, self.dec_norm))

    @torch.no_grad()
    def greedy(self, enc, max_len=1024):
        """Greedy decode with a KV cache. Returns token ids (without BOS, without EOS)."""
        ks = [None] * L; vs = [None] * L
        ck = [l.cross.heads(l.cross.k(enc)) for l in self.dec]
        cv = [l.cross.heads(l.cross.v(enc)) for l in self.dec]
        rel = torch.arange(32)
        tok, out = 0, []
        for t in range(max_len):
            x = self.embed(torch.tensor([[tok]]))
            b = t5_bucket(torch.arange(t + 1) - t, False)
            for i, l in enumerate(self.dec):
                h = rms(x, l.ln_self)
                a = l.self_attn
                q, k, v = a.heads(a.q(h)), a.heads(a.k(h)), a.heads(a.v(h))
                ks[i] = k if ks[i] is None else torch.cat([ks[i], k], 2)
                vs[i] = v if vs[i] is None else torch.cat([vs[i], v], 2)
                w = torch.softmax(q @ ks[i].transpose(-1, -2) + l.relpos[:, b][:, None, :], -1) @ vs[i]
                x = x + a.o(w.transpose(1, 2).reshape(1, 1, D))
                h = rms(x, l.ln_cross)
                c = l.cross
                w = torch.softmax(c.heads(c.q(h)) @ ck[i].transpose(-1, -2), -1) @ cv[i]
                x = x + c.o(w.transpose(1, 2).reshape(1, 1, D))
                x = x + l.mlp(rms(x, l.ln_mlp))
            logits = self.logits(rms(x, self.dec_norm))[0, -1]
            tok = int(logits.argmax())
            if tok == EOS:
                break
            out.append(tok)
        return out


def load(path):
    W = {k: torch.from_numpy(v) for k, v in np.load(path).items()}
    m = InkSight()
    sd = {}
    vit = m.vit
    with torch.no_grad():
        vit.patch.weight.copy_(W['vit.patch.w'].permute(3, 2, 0, 1)); vit.patch.bias.copy_(W['vit.patch.b'])
        vit.cls.copy_(W['vit.cls']); vit.pos.copy_(W['vit.pos'])
        vit.norm.bias.copy_(W['vit.norm.a']); vit.norm.weight.copy_(W['vit.norm.b'])
        for i, b in enumerate(vit.blocks):
            g = lambda n: W[f'vit.{i}.{n}']
            b.ln0.bias.copy_(g('ln0.a')); b.ln0.weight.copy_(g('ln0.b'))
            b.ln1.bias.copy_(g('ln1.a')); b.ln1.weight.copy_(g('ln1.b'))
            for n in 'qkv':
                getattr(b, n).weight.copy_(g(f'{n}.w').reshape(D, D).T); getattr(b, n).bias.copy_(g(f'{n}.b').reshape(D))
            b.o.weight.copy_(g('o.w').reshape(D, D).T); b.o.bias.copy_(g('o.b'))
            b.fc1.weight.copy_(g('mlp.w0').T); b.fc1.bias.copy_(g('mlp.b0'))
            b.fc2.weight.copy_(g('mlp.w1').T); b.fc2.bias.copy_(g('mlp.b1'))
        m.img_proj.weight.copy_(W['img_proj'].T)
        m.embed.weight.copy_(W['embed'])
        m.enc_norm.copy_(W['enc.norm']); m.dec_norm.copy_(W['dec.norm'])
        m.logits.weight.copy_(W['dec.logits'].T)
        for i, l in enumerate(m.enc):
            e = lambda n: W['enc.' + n][:, i] if W['enc.' + n].ndim == 3 and n not in ('relpos', 'mm_relpos') else None
            for n in 'qkvo':
                getattr(l.attn, n).weight.copy_(W[f'enc.attn.{n}'][:, i].T)
            l.mlp.wi0.weight.copy_(W['enc.mlp.wi0'][:, i].T); l.mlp.wi1.weight.copy_(W['enc.mlp.wi1'][:, i].T)
            l.mlp.wo.weight.copy_(W['enc.mlp.wo'][:, i].T)
            l.ln_attn.copy_(W['enc.ln_attn'][:, i]); l.ln_mlp.copy_(W['enc.ln_mlp'][:, i])
            l.relpos.copy_(W['enc.relpos'][:, i]); l.mm.copy_(W['enc.mm_relpos'][:, i])
        for i, l in enumerate(m.dec):
            for n in 'qkvo':
                getattr(l.self_attn, n).weight.copy_(W[f'dec.self.{n}'][:, i].T)
                getattr(l.cross, n).weight.copy_(W[f'dec.cross.{n}'][:, i].T)
            l.mlp.wi0.weight.copy_(W['dec.mlp.wi0'][:, i].T); l.mlp.wi1.weight.copy_(W['dec.mlp.wi1'][:, i].T)
            l.mlp.wo.weight.copy_(W['dec.mlp.wo'][:, i].T)
            l.ln_self.copy_(W['dec.ln_self'][:, i]); l.ln_cross.copy_(W['dec.ln_cross'][:, i]); l.ln_mlp.copy_(W['dec.ln_mlp'][:, i])
            l.relpos.copy_(W['dec.relpos'][:, i])
    return m.eval()
