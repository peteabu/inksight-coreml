"""Cut a notebook photo into word crops: dark-ink mask (local threshold), ruled lines removed,
letters merged sideways into words, connected boxes kept. Writes crops + a boxes preview."""
import sys, os, numpy as np
from PIL import Image, ImageDraw, ImageOps
from scipy import ndimage as nd
src, dest, rot = sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 0
os.makedirs(dest, exist_ok=True)
im = ImageOps.exif_transpose(Image.open(src)).convert('RGB')
if rot: im = im.rotate(rot, expand=True)
g = np.asarray(im.convert('L'), np.float32)
bg = nd.uniform_filter(nd.grey_closing(g, size=(25, 25)), 61)
ink = (bg - g) > np.maximum(28, 0.22 * bg)
# drop long thin horizontal runs (ruled lines)
lines = nd.binary_opening(ink, structure=np.ones((1, 61)))
ink &= ~nd.binary_dilation(lines, structure=np.ones((5, 1)))
ink = nd.binary_opening(ink, structure=np.ones((2, 2)))
H = int(sys.argv[4]) if len(sys.argv) > 4 else 18      # gap that still counts as inside a word
merged = nd.binary_dilation(ink, structure=np.ones((7, H)))
lab, n = nd.label(merged)
boxes = []
for i, sl in enumerate(nd.find_objects(lab)):
    y0, y1, x0, x1 = sl[0].start, sl[0].stop, sl[1].start, sl[1].stop
    h, w = y1 - y0, x1 - x0
    if h < 25 or w < 30 or h > 260 or ink[sl][lab[sl] == i + 1].sum() < 150: continue
    boxes.append((y0, x0, y1, x1))
boxes.sort(key=lambda b: (b[0] // 60, b[1]))
prev = im.copy(); d = ImageDraw.Draw(prev)
for k, (y0, x0, y1, x1) in enumerate(boxes):
    p = 6
    im.crop((max(0, x0 - p), max(0, y0 - p), x1 + p, y1 + p)).save(f'{dest}/w{k:03d}.png')
    d.rectangle([x0, y0, x1, y1], outline=(255, 0, 0), width=3); d.text((x0, y0 - 12), str(k), fill=(0, 0, 255))
import json; json.dump({'rot': rot, 'pad': 6, 'boxes': [list(map(int, b)) for b in boxes]}, open(f'{dest}/_boxes.json', 'w'))
prev.thumbnail((1600, 1600)); prev.save(f'{dest}/_boxes.jpg'); print(len(boxes), 'words')
