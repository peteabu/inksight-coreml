"""Reference runs of the original TF model: preprocessed inputs and output tokens."""
import os, sys, time, numpy as np
os.environ["TF_CPP_MIN_LOG_LEVEL"]="3"
import tensorflow as tf, tensorflow_text  # noqa
from PIL import Image
ROOT = os.path.expanduser(os.environ.get('INKSIGHT_WORK', '~/inksight-work'))
m = tf.saved_model.load(os.path.join(ROOT,'model'))

def pad224(image):
    w, h = image.size; r = min(224 / w, 224 / h)
    image = image.resize((max(1, int(w * r)), max(1, int(h * r))), Image.LANCZOS)
    w, h = image.size
    c = Image.new("RGB", (224, 224), (255, 255, 255)); c.paste(image, ((224 - w) // 2, (224 - h) // 2)); return c

def prep(img, prompt="Recognize and derender."):
    enc = tf.reshape(tf.io.encode_jpeg(np.asarray(img)), (1, 1))
    return m.preproc_func({'image/encoded': enc, 'input_text': tf.constant([prompt])})

if __name__ == '__main__':
    img = pad224(Image.open(os.path.join(ROOT,'repo/test_inputs/word.jpg')).convert('RGB'))
    img.save(os.path.join(ROOT,'port/word224.png'))
    outs = prep(img)
    print(type(outs), list(outs.keys()) if hasattr(outs,'keys') else None)
    print(m.tpu_func.concrete_functions[0].structured_input_signature)
    d = {}
    for n,o in outs.items():
        a = o.numpy(); d[n]=a
        print(n, a.shape, a.dtype, a.ravel()[:20], 'nonzero', np.count_nonzero(a))
    im = d['image_dense'].reshape(224,224,3)
    print('image range', im.min(), im.max(), im[0,0], 'mean', im.mean())
    t=time.time()
    res = m.tpu_func(outs)
    print('tpu_func', time.time()-t, [ (r.shape, r.dtype) for r in res])
    toks = res[0].numpy()
    d['out_tokens'] = toks; d['out_score'] = res[1].numpy()
    print(toks.ravel()[:80], res[1].numpy())
    np.savez(os.path.join(ROOT,'port/ref_word.npz'), **d)
