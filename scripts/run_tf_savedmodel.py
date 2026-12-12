"""Runs InkSight on word images and reports time, memory and the traced strokes."""
import os, re, sys, time, resource
import numpy as np
from PIL import Image, ImageDraw, ImageFont

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
import tensorflow as tf
import tensorflow_text  # noqa: F401  (registers the ops the model uses)

ROOT = sys.argv[1]
OUT = os.path.join(ROOT, "out")
os.makedirs(OUT, exist_ok=True)


def rss_mb():
    # macOS reports ru_maxrss in bytes.
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6


def pad224(image):
    w, h = image.size
    r = min(224 / w, 224 / h)
    image = image.resize((max(1, int(w * r)), max(1, int(h * r))), Image.LANCZOS)
    w, h = image.size
    canvas = Image.new("RGB", (224, 224), (255, 255, 255))
    canvas.paste(image, ((224 - w) // 2, (224 - h) // 2))
    return canvas


def detokenize(text):
    tokens = [int(t) for t in re.findall(r"<ink_token_(\d+)>", text)]
    n = 225
    start = n * 2
    strokes, cur, i = [], [], 0
    while i < len(tokens):
        t = tokens[i]
        if t == start:
            if cur: strokes.append(cur)
            cur = []; i += 1
        elif i + 1 < len(tokens) and tokens[i + 1] != start:
            x, y = t, tokens[i + 1] - n
            if 0 <= x <= 224 and 0 <= y <= 224: cur.append((x, y))
            i += 2
        else:
            i += 1
    if cur: strokes.append(cur)
    return strokes


def words_from_line(path):
    """Splits a one-line photo into words at wide vertical gaps of paper."""
    img = Image.open(path).convert("RGB")
    g = np.asarray(img.convert("L"), dtype=np.float32)
    ink = g < (np.median(g) - 60)
    # Ignore ruled lines: rows that are mostly 'ink' across the width.
    ink[ink.mean(axis=1) > 0.3] = False
    cols = ink.sum(axis=0) > 1
    rows = np.where(ink.sum(axis=1) > 1)[0]
    top, bottom = max(0, rows.min() - 10), min(g.shape[0], rows.max() + 10)
    gap_needed = max(8, int((bottom - top) * 0.18))
    words, start, gap = [], None, 0
    for x, on in enumerate(cols):
        if on:
            if start is None: start = x
            gap = 0
        elif start is not None:
            gap += 1
            if gap >= gap_needed:
                words.append((start, x - gap)); start, gap = None, 0
    if start is not None: words.append((start, len(cols) - 1))
    return [img.crop((max(0, a - 8), top, min(img.width, b + 8), bottom)) for a, b in words if b - a > 6]


def joined_samples():
    font = ImageFont.truetype("/System/Library/Fonts/Supplemental/SnellRoundhand.ttc", 120)
    out = []
    for word in ["minimum", "handwriting", "wonderful", "the"]:
        box = font.getbbox(word)
        im = Image.new("RGB", (box[2] + 60, box[3] - box[1] + 60), (247, 243, 233))
        ImageDraw.Draw(im).text((30, 30 - box[1]), word, font=font, fill=(25, 25, 40))
        out.append((word, im))
    return out


print(f"before load: {rss_mb():.0f} MB")
t = time.perf_counter()
model = tf.saved_model.load(os.path.join(ROOT, "model"))
cf = model.signatures["serving_default"]
print(f"loaded in {time.perf_counter() - t:.1f}s, memory {rss_mb():.0f} MB")

samples = [("word", Image.open(os.path.join(ROOT, "repo/test_inputs/word.jpg")).convert("RGB"))]
samples += [(f"page{i}", w) for i, w in enumerate(words_from_line(os.path.join(ROOT, "repo/test_inputs/page.jpg")))]
samples += [(f"joined-{w}", im) for w, im in joined_samples()]

sheet = []
for name, im in samples:
    padded = pad224(im)
    encoded = tf.reshape(tf.io.encode_jpeg(np.asarray(padded)), (1, 1))
    t = time.perf_counter()
    out = cf(input_text=tf.constant(["Recognize and derender."]), **{"image/encoded": encoded})
    text = out["output_0"].numpy()[0][0].decode()
    dt = time.perf_counter() - t
    strokes = detokenize(text)
    read = re.sub(r"<ink_token_\d+>|<[^>]+>", "", text).strip()
    print(f"{name:20s} read {read[:30]!r:34s} strokes {len(strokes):3d}  {dt:5.1f}s  memory {rss_mb():.0f} MB")
    # Original on the left, traced strokes in colour on the right.
    trace = Image.new("RGB", (224, 224), (255, 255, 255))
    d = ImageDraw.Draw(trace)
    for k, s in enumerate(strokes):
        hue = [(220, 40, 40), (40, 120, 220), (30, 160, 70), (200, 120, 0), (150, 50, 190), (0, 150, 160)][k % 6]
        if len(s) == 1: d.ellipse([s[0][0] - 1, s[0][1] - 1, s[0][0] + 1, s[0][1] + 1], fill=hue)
        else: d.line(s, fill=hue, width=2, joint="curve")
    pair = Image.new("RGB", (448, 224), (255, 255, 255))
    pair.paste(padded, (0, 0)); pair.paste(trace, (224, 0))
    sheet.append(pair)

cols = 2
rows = (len(sheet) + cols - 1) // cols
grid = Image.new("RGB", (448 * cols + 10 * (cols - 1), 224 * rows + 10 * (rows - 1)), (180, 180, 180))
for i, p in enumerate(sheet):
    grid.paste(p, ((i % cols) * 458, (i // cols) * 234))
grid.save(os.path.join(OUT, "sheet.png"))
print(f"peak memory {rss_mb():.0f} MB")
