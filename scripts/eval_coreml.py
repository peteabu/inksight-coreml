"""Run every test word through a Core ML variant; compare with the fp32 PyTorch reference."""
import os, sys, json, time, glob, numpy as np
from PIL import Image
sys.path.insert(0, os.path.dirname(__file__))
import coremltools as ct, strokes as S
R = os.path.expanduser(os.environ.get('INKSIGHT_WORK', '~/inksight-work'))
d = f'{R}/{sys.argv[1]}'
cu = {'all': ct.ComputeUnit.ALL, 'gpu': ct.ComputeUnit.CPU_AND_GPU, 'ane': ct.ComputeUnit.CPU_AND_NE}[sys.argv[2] if len(sys.argv) > 2 else 'ane']
voc = json.load(open(f'{d}/vocab.json')); ids = voc['ids']; inv = {o: n for n, o in enumerate(ids)}
import sentencepiece as spm
sp = spm.SentencePieceProcessor(model_file=f'{R}/port/spm.model')
enc = ct.models.MLModel(f'{d}/InkSightEncoder.mlpackage', compute_units=cu)
dec = ct.models.MLModel(f'{d}/InkSightDecoder.mlpackage', compute_units=cu)

def looping(out, win=48):
    """True when the tail is a short repeating cycle (the model's runaway case)."""
    if len(out) < 2 * win: return False
    tail = out[-win:]
    return any(tail[p:] == tail[:-p] for p in range(1, 13))

def run(png):
    x = (np.asarray(Image.open(png).convert('RGB'), np.float32) / 127.5 - 1).transpose(2, 0, 1)[None].astype(np.float16)
    t0 = time.time(); e = enc.predict({'image': x}); te = time.time() - t0
    K, V = e['crossK'], e['crossV']
    st = dec.make_state(); tok, out = 0, []; t0 = time.time()
    for i in range(1024):
        lg = dec.predict({'token': np.array([[inv[tok]]], np.int32), 'pos': np.array([i], np.int32), 'crossK': K, 'crossV': V}, state=st)['logits']
        tok = ids[int(np.argmax(lg))]
        if tok == 1 or looping(out): break
        out.append(tok)
    return out, te, time.time() - t0

rows = []
for png in sorted(glob.glob(f'{R}/testset/*.png')):
    name = os.path.basename(png)[:-4]
    ref = np.load(png[:-4] + '.ref.npy').tolist()
    out, te, td = run(png)
    n = min(len(out), len(ref))
    c = S.chamfer(S.strokes(ref[:n]), S.strokes(out[:n]))
    tr, to = sp.decode(S.split(ref)[0]), sp.decode(S.split(out)[0])
    rows.append((name, len(ref), len(out), c, tr == to, te, td))
    print(f'{name:20s} ref {len(ref):4d} got {len(out):4d}  chamfer {c:6.2f}px  text {to!r:22s} same={tr == to}  enc {te*1000:.0f}ms  dec {td:.1f}s ({1000*td/max(1,len(out)):.1f}ms/tok)')
json.dump(rows, open(f'{d}/eval_{sys.argv[2] if len(sys.argv) > 2 else "ane"}.json', 'w'))
cs = [r[3] for r in rows]
print(f'median chamfer {np.median(cs):.2f}px  mean {np.mean(cs):.2f}px  text same {sum(r[4] for r in rows)}/{len(rows)}')
