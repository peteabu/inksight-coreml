"""Evaluate intermediate tensors of the original TF graph (no decode loop)."""
import os, sys, re, numpy as np
os.environ["TF_CPP_MIN_LOG_LEVEL"]="3"
import tensorflow as tf, tensorflow_text  # noqa
ROOT = os.path.expanduser(os.environ.get('INKSIGHT_WORK', '~/inksight-work'))
m = tf.saved_model.load(os.path.join(ROOT,'model'))
cf = m.tpu_func.concrete_functions[0]
gd = cf.graph.as_graph_def()
ops = [n for n in gd.node]
print('nodes', len(ops))
reads = [n for n in ops if n.op == 'ReadVariableOp']
print('reads', len(reads), reads[0].name, list(reads[0].input))
phs = [n.name for n in ops if n.op=='Placeholder']
print('placeholders', phs[:8], len(phs))

# ---- feed variables, fetch intermediates ----
r = tf.train.load_checkpoint(os.path.join(ROOT,'model/variables/variables'))
g = tf.Graph()
with g.as_default():
    tf.compat.v1.import_graph_def(gd, name='')
feeds = {}
for n in reads:
    i = int(re.match(r'jax2tf_arg_(\d+)_', n.input[0]).group(1))
    feeds[g.get_tensor_by_name(n.name + ':0')] = r.get_tensor(f'_variables/{i}/.ATTRIBUTES/VARIABLE_VALUE')
ref = np.load(os.path.join(ROOT, 'port/ref_word.npz'))
for k in ['decoder_input_tokens','decoder_loss_weights','decoder_target_tokens','image_dense','text_tokens']:
    feeds[g.get_tensor_by_name('x_' + k + ':0')] = ref[k]
P = 'jax2tf_unknown_/pjit_model_fn_/MultimodalEncoderDecoderWithViT/'
V = P + 'MultimodalEncoderDecoderWithViT.encode/vit_encoder.encode_image_sequence/vit_encoder/'
fetch = dict(a.split('=',1) for a in sys.argv[1:])
fetch = {k: v.replace('{P}', P).replace('{V}', V) for k, v in fetch.items()}
with tf.compat.v1.Session(graph=g) as s:
    out = s.run({k: g.get_tensor_by_name(v) for k, v in fetch.items()}, feeds)
for k, v in out.items():
    v = np.asarray(v, dtype=np.float32); out[k] = v; print(k, v.shape)
np.savez(os.path.join(ROOT, 'port/probe_out.npz'), **out)
