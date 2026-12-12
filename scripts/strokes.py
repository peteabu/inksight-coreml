"""Token ids -> text and strokes, plus a stroke-distance metric."""
import numpy as np
INK0, N = 19815, 225
def split(tokens):
    text, ink = [], []
    for t in tokens:
        if t == 1: break
        (ink if INK0 <= t < INK0 + 2 * N + 1 else text).append(t)
    return text, [t - INK0 for t in ink]
def strokes(tokens):
    _, ink = split(tokens)
    out, cur, i = [], [], 0
    while i < len(ink):
        t = ink[i]
        if t == 2 * N:
            if cur: out.append(cur)
            cur = []; i += 1
        elif i + 1 < len(ink) and ink[i + 1] != 2 * N:
            x, y = t, ink[i + 1] - N
            if 0 <= x < N and 0 <= y < N: cur.append((x, y))
            i += 2
        else: i += 1
    if cur: out.append(cur)
    return out
def points(st): return np.array([p for s in st for p in s], np.float32).reshape(-1, 2)
def chamfer(a, b):
    """Mean distance (px on the 224 grid) from each point to the nearest point of the other, averaged both ways."""
    A, B = points(a), points(b)
    if len(A) == 0 or len(B) == 0: return float('inf')
    d = np.sqrt(((A[:, None] - B[None]) ** 2).sum(-1))
    return float((d.min(1).mean() + d.min(0).mean()) / 2)
