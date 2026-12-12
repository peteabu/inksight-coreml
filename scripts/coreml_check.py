"""Run the Core ML models on this Mac and compare strokes with the TF reference."""
import os, sys, json, time, numpy as np
sys.path.insert(0, os.path.dirname(__file__))
import coremltools as ct, strokes as S
R = os.path.expanduser(os.environ.get('INKSIGHT_WORK', '~/inksight-work'))
d = sys.argv[1] if len(sys.argv) > 1 else f'{R}/coreml'
cu = {'all': ct.ComputeUnit.ALL, 'gpu': ct.ComputeUnit.CPU_AND_GPU, 'ane': ct.ComputeUnit.CPU_AND_NE, 'cpu': ct.ComputeUnit.CPU_ONLY}[sys.argv[2] if len(sys.argv) > 2 else 'gpu']
voc = json.load(open(f'{d}/vocab.json')); ids = voc['ids']; inv = {o: n for n, o in enumerate(ids)}
ref = np.load(f'{R}/port/ref_word.npz')
t = time.time()
enc = ct.models.MLModel(f'{d}/InkSightEncoder.mlpackage', compute_units=cu)
dec = ct.models.MLModel(f'{d}/InkSightDecoder.mlpackage', compute_units=cu)
print('load', round(time.time() - t, 1))
img = ref['image_dense'].reshape(1, 224, 224, 3).transpose(0, 3, 1, 2).astype(np.float16)
t = time.time(); e = enc.predict({'image': img}); print('encode', round(time.time() - t, 3))
K, V = e['crossK'].astype(np.float16), e['crossV'].astype(np.float16)
FIXED = 'pos' in [i.name for i in dec.get_spec().description.input]
st = dec.make_state(); tok, out = 0, []; t = time.time()
N = int(sys.argv[3]) if len(sys.argv) > 3 else 1024
for i in range(N):
    lg = dec.predict({'token': np.array([[inv[tok]]], np.int32), **({'pos': np.array([i], np.int32)} if FIXED else {'mask': np.zeros((1, i + 1), np.float16)}), 'crossK': K, 'crossV': V}, state=st)['logits']
    tok = ids[int(np.argmax(lg))]
    if tok == 1: break
    out.append(tok)
dt = time.time() - t
print(f'decode {len(out)} tokens {dt:.1f}s ({1000*dt/max(1,len(out)):.1f} ms/token)')
tf = ref['out_tokens'].ravel().tolist()
same = next((i for i, (a, b) in enumerate(zip(out, tf)) if a != b), len(out))
print('match prefix with TF', same, ' chamfer px', round(S.chamfer(S.strokes(tf[:len(out)]), S.strokes(out)), 3))
np.save(f'{d}/word_tokens.npy', np.array(out))
