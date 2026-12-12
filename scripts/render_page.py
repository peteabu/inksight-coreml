"""Draw traced strokes back onto the whole photo: faded photo, coloured strokes per word, read text above.
usage: render_page.py <photo> <crops dir with _boxes.json> <outs dir> <dest.jpg>"""
import sys, json, os, numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps
photo, crops, outs, dest = sys.argv[1:5]
meta = json.load(open(f'{crops}/_boxes.json')); pad = meta['pad']
im = ImageOps.exif_transpose(Image.open(photo)).convert('RGB')
if meta['rot']: im = im.rotate(meta['rot'], expand=True)
faded = Image.blend(im.convert('L').convert('RGB'), Image.new('RGB', im.size, 'white'), 0.55)
clean = Image.new('RGB', im.size, 'white')
font = ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf', max(14, im.width // 90))
cols = [(220,40,40),(40,110,220),(20,150,60),(200,110,0),(150,50,190),(0,140,150)]
for img in (faded, clean):
    d = ImageDraw.Draw(img)
    for k, (y0, x0, y1, x1) in enumerate(meta['boxes']):
        f = f'{outs}/w{k:03d}.json'
        if not os.path.exists(f): continue
        j = json.load(open(f))
        if j['tokens'] < 15: continue
        ox, oy = max(0, x0 - pad), max(0, y0 - pad)
        sts = j['strokes']
        if sts and len(sts[0]) == 1 and sts[0][0][0] <= 3 * max(j['width'], j['height']) / 224: sts = sts[1:]  # start marker
        for s, st in enumerate(sts):
            pts = [(ox + x, oy + y) for x, y in st]
            if len(pts) == 1: d.ellipse([pts[0][0]-2, pts[0][1]-2, pts[0][0]+2, pts[0][1]+2], fill=cols[s % 6])
            else: d.line(pts, fill=cols[s % 6], width=max(2, im.width // 600), joint='curve')
        if img is clean: d.text((x0, y0 - font.size - 2), j['text'], fill=(90, 90, 90), font=font)
kept = [b for k, b in enumerate(meta['boxes']) if os.path.exists(f'{outs}/w{k:03d}.json') and json.load(open(f'{outs}/w{k:03d}.json'))['tokens'] >= 15]
m = 60; cy0 = max(0, min(b[0] for b in kept) - m); cx0 = max(0, min(b[1] for b in kept) - m)
cy1 = min(im.height, max(b[2] for b in kept) + m); cx1 = min(im.width, max(b[3] for b in kept) + m)
faded, clean = faded.crop((cx0, cy0, cx1, cy1)), clean.crop((cx0, cy0, cx1, cy1))
w, h = faded.size
out = Image.new('RGB', (w * 2 + 20, h), (200, 200, 200)); out.paste(faded, (0, 0)); out.paste(clean, (w + 20, 0))
out.thumbnail((2400, 2400)); out.save(dest, quality=88); print('saved', dest, out.size)
