"""Export InkSight weights from the TF SavedModel to a float32 .npz with readable names."""
import os, numpy as np
os.environ["TF_CPP_MIN_LOG_LEVEL"]="3"
import tensorflow as tf
ROOT = os.path.expanduser(os.environ.get('INKSIGHT_WORK', '~/inksight-work'))
r = tf.train.load_checkpoint(os.path.join(ROOT,'model/variables/variables'))
def V(i): return r.get_tensor(f'_variables/{i}/.ATTRIBUTES/VARIABLE_VALUE').astype(np.float32)
W = {}
# Decoder (scanned: layer axis is 1 for kernels/scales; relpos [L?,H,B] checked below)
dec = {0:'cross.k',1:'cross.o',2:'cross.q',3:'cross.v',4:'mlp.wi0',5:'mlp.wi1',6:'mlp.wo',
       7:'ln_cross',8:'ln_mlp',9:'ln_self',10:'relpos',11:'self.k',12:'self.o',13:'self.q',14:'self.v'}
enc = {17:'attn.k',18:'attn.o',19:'attn.q',20:'attn.v',21:'mlp.wi0',22:'mlp.wi1',23:'mlp.wo',
       24:'mm_relpos',25:'ln_attn',26:'ln_mlp',27:'relpos'}
for i,n in dec.items(): W['dec.'+n] = V(i)
for i,n in enc.items(): W['enc.'+n] = V(i)
W['dec.norm']=V(15); W['dec.logits']=V(16); W['enc.norm']=V(28); W['img_proj']=V(29); W['embed']=V(30)
W['vit.norm.a']=V(31); W['vit.norm.b']=V(32)
names = ['ln0.a','ln0.b','ln1.a','ln1.b','mlp.b0','mlp.w0','mlp.b1','mlp.w1',
         'k.b','k.w','o.b','o.w','q.b','q.w','v.b','v.w']
# Blocks are stored in alphabetical name order: encoderblock_0, _1, _10, _11, _2, ...
for slot, L in enumerate(sorted(range(12), key=str)):
    for j,n in enumerate(names): W[f'vit.{L}.{n}'] = V(33+16*slot+j)
W['vit.pos']=V(225); W['vit.cls']=V(226); W['vit.patch.b']=V(227); W['vit.patch.w']=V(228)
for k in ['vit.norm.a','vit.norm.b','vit.0.ln0.a','vit.0.ln0.b']: print(k, W[k].mean(), W[k].std())
np.savez(os.path.join(ROOT,'port/weights_f32.npz'), **W)
print('saved', sum(v.size for v in W.values())/1e6, 'M params')
