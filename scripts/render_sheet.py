"""Draw each word with its traced strokes beside it: photo | strokes | strokes over photo."""
import json, os, sys, glob
from PIL import Image, ImageDraw, ImageFont
words, outs, dest = sys.argv[1], sys.argv[2], sys.argv[3]
cols = [(220,40,40),(40,120,220),(30,160,70),(200,120,0),(150,50,190),(0,150,160)]
font = ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf', 22)
rows = []
for png in sorted(glob.glob(f'{words}/*.png')):
    name = os.path.basename(png)[:-4]
    j = json.load(open(f'{outs}/{name}.json'))
    im = Image.open(png).convert('RGB')
    s = 220 / max(im.width, im.height) * (1.6 if im.width > im.height else 1)
    s = min(s, 520 / im.width, 220 / im.height)
    w, h = int(im.width * s), int(im.height * s)
    a = im.resize((w, h))
    b = Image.new('RGB', (w, h), 'white'); c = a.copy().convert('L').convert('RGB')
    c = Image.blend(c, Image.new('RGB', (w, h), 'white'), 0.6)
    for img in (b, c):
        d = ImageDraw.Draw(img)
        for k, st in enumerate(j['strokes']):
            pts = [(x * s, y * s) for x, y in st]
            if len(pts) == 1: d.ellipse([pts[0][0]-2, pts[0][1]-2, pts[0][0]+2, pts[0][1]+2], fill=cols[k % 6])
            else: d.line(pts, fill=cols[k % 6], width=3, joint='curve')
    row = Image.new('RGB', (3 * 530, h + 40), 'white')
    for i, p in enumerate((a, b, c)): row.paste(p, (i * 530, 36))
    ImageDraw.Draw(row).text((4, 4), f'{name}:  read "{j["text"]}"   {len(j["strokes"])} strokes, {j["tokens"]} tokens, {j["seconds"]:.1f}s', fill='black', font=font)
    rows.append(row)
H = sum(r.height + 8 for r in rows)
sheet = Image.new('RGB', (3 * 530, H), (200, 200, 200)); y = 0
for r in rows: sheet.paste(r, (0, y)); y += r.height + 8
sheet.save(dest); print('saved', dest, sheet.size)
