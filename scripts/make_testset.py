"""Build the word test set (224x224 PNGs) and PyTorch fp32 reference tokens."""
import os, sys, importlib.util, numpy as np, torch
from PIL import Image
sys.path.insert(0, os.path.dirname(__file__))
import inksight_torch as it
R = os.path.expanduser(os.environ.get('INKSIGHT_WORK', '~/inksight-work'))
spec = importlib.util.spec_from_file_location('t', f'{R}/scripts/test.py')
src = open(f'{R}/scripts/test.py').read()
src = src[:src.index('print(f"before load')]  # only the helper functions
src = src.replace('import tensorflow as tf', '').replace('import tensorflow_text  # noqa: F401  (registers the ops the model uses)', '').replace('ROOT = sys.argv[1]', f'ROOT = "{R}"')
ns = {}; exec(src, ns)
samples = [('word', Image.open(f'{R}/repo/test_inputs/word.jpg').convert('RGB'))]
samples += [(f'page{i}', w) for i, w in enumerate(ns['words_from_line'](f'{R}/repo/test_inputs/page.jpg'))]
samples += [(f'joined-{w}', im) for w, im in ns['joined_samples']()]
m = it.load(f'{R}/port/weights_f32.npz')
for name, im in samples:
    p = ns['pad224'](im); p.save(f'{R}/testset/{name}.png')
    x = torch.from_numpy(np.asarray(p, np.float32) / 127.5 - 1).permute(2, 0, 1)[None]
    with torch.no_grad():
        out = m.greedy(m.encode(x, it.PROMPT_RECOGNIZE), max_len=1024)
    np.save(f'{R}/testset/{name}.ref.npy', np.array(out))
    print(name, len(out))
