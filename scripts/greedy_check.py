import os, sys, time, numpy as np, torch
sys.path.insert(0, os.path.dirname(__file__))
import inksight_torch as it
ROOT = os.path.expanduser(os.environ.get('INKSIGHT_WORK', '~/inksight-work'))
ref = np.load(f'{ROOT}/port/ref_word.npz')
m = it.load(f'{ROOT}/port/weights_f32.npz')
img = torch.from_numpy(ref['image_dense'].reshape(1,224,224,3)).permute(0,3,1,2).float()
t=time.time()
with torch.no_grad():
    enc = m.encode(img, it.PROMPT_RECOGNIZE)
    out = m.greedy(enc)
print('time', time.time()-t, 'len', len(out))
tf = ref['out_tokens'].ravel().tolist()
tf = tf[:tf.index(1)] if 1 in tf else tf
print('tf len', len(tf))
same = 0
for a,b in zip(out, tf):
    if a!=b: break
    same += 1
print('identical prefix', same, 'equal overall', out==tf)
print('mine', out[:40]); print('tf  ', tf[:40])
np.save(f'{ROOT}/port/torch_word_tokens.npy', np.array(out))
