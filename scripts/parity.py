import os, sys, numpy as np, torch
sys.path.insert(0, os.path.dirname(__file__))
import inksight_torch as it
ROOT = os.path.expanduser(os.environ.get('INKSIGHT_WORK', '~/inksight-work'))
ref = np.load(f'{ROOT}/port/ref_word.npz'); inter = np.load(f'{ROOT}/port/ref_word_inter.npz')
m = it.load(f'{ROOT}/port/weights_f32.npz')
img = torch.from_numpy(ref['image_dense'].reshape(1,224,224,3)).permute(0,3,1,2).float()
def cmp(name, a, b):
    a = np.asarray(a, np.float32); b = np.asarray(b, np.float32)
    print(f'{name:10s} maxabs {np.abs(a-b).max():.4f}  rel {np.linalg.norm(a-b)/np.linalg.norm(b):.4f}  cos {np.dot(a.ravel(),b.ravel())/np.linalg.norm(a)/np.linalg.norm(b):.6f}')
with torch.no_grad():
    v = m.vit(img); cmp('vit', v, inter['vit'])
    enc = m.encode(img, it.PROMPT_RECOGNIZE)
    T = enc.shape[1]
    cmp('enc_img', enc[0,:197], inter['enc'][0,:197]); cmp('enc_txt', enc[0,197:T], inter['enc'][0,197:T])
    toks = ref['decoder_input_tokens'][0][:2].tolist()
    lg = m.decode_full(enc, toks)
    cmp('logits', lg[0], inter['logits'][0,:2])
    print('argmax mine', lg[0].argmax(-1).tolist(), 'tf', inter['logits'][0,:2].argmax(-1).tolist())
