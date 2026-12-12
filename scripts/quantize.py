"""Make 8-bit and 4-bit weight-quantised copies of the Core ML models.
usage: quantize.py [tags...]   env SRC (default coreml_fixed), OUT_PREFIX (default coreml_), MODELS (default both)"""
import os, sys, glob, shutil, coremltools as ct
import coremltools.optimize.coreml as cto
R = os.path.expanduser(os.environ.get('INKSIGHT_WORK', '~/inksight-work'))
src = f"{R}/{os.environ.get('SRC', 'coreml_fixed')}"
prefix = os.environ.get('OUT_PREFIX', 'coreml_')
models = os.environ.get('MODELS', 'InkSightEncoder,InkSightDecoder').split(',')
cfgs = {
  'q8': cto.OptimizationConfig(global_config=cto.OpLinearQuantizerConfig(mode='linear_symmetric', dtype='int8', granularity='per_channel', weight_threshold=2048)),
  'q4': cto.OptimizationConfig(global_config=cto.OpLinearQuantizerConfig(mode='linear_symmetric', dtype='int4', granularity='per_block', block_size=32, weight_threshold=2048)),
  'p4': cto.OptimizationConfig(global_config=cto.OpPalettizerConfig(mode='kmeans', nbits=4, granularity='per_grouped_channel', group_size=16, weight_threshold=2048)),
}
for tag in sys.argv[1:] or cfgs:
    out = f'{R}/{prefix}{tag}'; os.makedirs(out, exist_ok=True)
    for f in glob.glob(f'{src}/*.json') + glob.glob(f'{src}/*.bin'):
        shutil.copy(f, out)
    for name in models:
        m = ct.models.MLModel(f'{src}/{name}.mlpackage', skip_model_load=True)
        q = (cto.palettize_weights if tag.startswith('p') else cto.linear_quantize_weights)(m, config=cfgs[tag])
        q.save(f'{out}/{name}.mlpackage'); print(tag, name, 'saved')
