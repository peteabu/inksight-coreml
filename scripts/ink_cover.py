"""How well traced strokes cover the ink in a photo crop. Ink = Otsu-dark pixels.
recall: share of ink pixels within 3% of the word height of a stroke; precision: share of stroke samples on/near ink."""
import json, sys, glob, os, numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage
words = sys.argv[1]; outs = sys.argv[2:]
def otsu(g):
    h = np.bincount(g.ravel(), minlength=256).astype(float); p = h / h.sum(); best, t = -1, 128
    for k in range(1, 255):
        w0, w1 = p[:k].sum(), p[k:].sum()
        if w0 == 0 or w1 == 0: continue
        m0 = (np.arange(k) * p[:k]).sum() / w0; m1 = (np.arange(k, 256) * p[k:]).sum() / w1
        v = w0 * w1 * (m0 - m1) ** 2
        if v > best: best, t = v, k
    return t
rows = {}
for png in sorted(glob.glob(f'{words}/*.png')):
    name = os.path.basename(png)[:-4]
    g = np.asarray(Image.open(png).convert('L')); ink = g < otsu(g)
    if ink.mean() > 0.5: ink = ~ink
    tol = max(2, 0.04 * min(g.shape))
    dink = ndimage.distance_transform_edt(~ink)
    for o in outs:
        j = json.load(open(f'{o}/{name}.json'))
        im = Image.new('L', (g.shape[1], g.shape[0]), 0); d = ImageDraw.Draw(im)
        pts = []
        for st in j['strokes']:
            p = [tuple(x) for x in st]; pts += p
            if len(p) > 1: d.line(p, fill=255, width=1)
            else: d.point(p, 255)
        sm = np.asarray(im) > 0
        if not sm.any(): rows.setdefault(name, []).append((0, 0, j['text'])); continue
        dst = ndimage.distance_transform_edt(~sm)
        rec = (dst[ink] <= tol).mean(); prec = (dink[sm] <= tol).mean()
        rows.setdefault(name, []).append((rec, prec, j['text']))
print(f"{'word':20}" + ''.join(f"{os.path.basename(o):>34}" for o in outs))
tot = np.zeros((len(outs), 2))
for n, r in rows.items():
    print(f"{n:20}" + ''.join(f"  rec {a:.2f} prec {b:.2f} {t[:12]:>12}" for a, b, t in r))
    tot += np.array([[a, b] for a, b, _ in r])
print(f"{'MEAN':20}" + ''.join(f"  rec {a:.2f} prec {b:.2f} {'':>12}" for a, b in tot / len(rows)))
