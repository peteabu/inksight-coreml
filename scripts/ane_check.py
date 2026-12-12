"""Greedy decode with the all-ANE decoder, the app's job done in numpy; compare with the reference tokens."""
import os, sys, time, json, numpy as np, coremltools as ct
R = os.path.expanduser(os.environ.get('INKSIGHT_WORK', '~/inksight-work'))
enc_dir, dec_dir = sys.argv[1], sys.argv[2]
cu = ct.ComputeUnit.CPU_AND_NE
enc = ct.models.MLModel(f'{enc_dir}/InkSightEncoder.mlpackage', compute_units=cu)
dec = ct.models.MLModel(f'{dec_dir}/InkSightDecoder.mlpackage', compute_units=cu)
V = json.load(open(f'{dec_dir}/vocab.json')); L, H, HD, D, M = V['layers'], V['heads'], V['head_dim'], V['dim'], V['maxlen']
ids = V['ids']; idx = {t: i for i, t in enumerate(ids)}
emb = np.fromfile(f'{dec_dir}/embed.bin', np.float16).reshape(len(ids), D)
rel = np.fromfile(f'{dec_dir}/reltab.bin', np.float16).reshape(L, H, M)
ref = np.load(f'{R}/port/ref_word.npz')
img = ref['image_dense'].reshape(1, 224, 224, 3).transpose(0, 3, 1, 2)
o = enc.predict({'image': img.astype(np.float16)})
kc = np.zeros((L, H, HD, M), np.float16); vc = np.zeros((L, H, M, HD), np.float16)
bias = np.full((L, H, 1, M + 1), -30000, np.float16)
out, cur, times = [], 0, []
for pos in range(M):
    bias[..., 0, :M] = -30000
    if pos: bias[..., 0, :pos] = rel[:, :, pos - np.arange(pos)]
    bias[..., 0, M] = rel[:, :, 0]
    t = time.time()
    r = dec.predict({'x': emb[idx[cur]][None, None], 'kc': kc, 'vc': vc, 'bias': bias, 'crossK': o['crossK'], 'crossV': o['crossV']})
    times.append(time.time() - t)
    kc[:, :, :, pos] = r['knew'][:, :, 0, :]; vc[:, :, pos, :] = r['vnew'][:, :, 0, :]
    cur = ids[int(np.argmax(r['logits']))]
    if cur == 1: break
    out.append(cur)
want = [int(t) for t in ref['out_tokens'].ravel() if t not in (0, 1)]
n = min(len(out), len(want)); agree = sum(a == b for a, b in zip(out, want))
print(f'tokens {len(out)} vs ref {len(want)}; first {n}: {agree} equal; first diff at',
      next((i for i in range(n) if out[i] != want[i]), None), f'| median step {np.median(times[5:])*1000:.1f} ms (python, includes copies)')
np.save(f'{dec_dir}/check_tokens.npy', np.array(out))
