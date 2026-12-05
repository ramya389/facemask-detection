"""Compatibility patch for TensorFlow >= 2.15 + TF Object Detection API.

tf_slim calls control_flow_ops.cond/case/while_loop/switch_case, which newer TF
versions no longer expose. Without this, training crashes while decoding images with:
    AttributeError: module 'tensorflow.python.ops.control_flow_ops' has no attribute 'cond'

Run once after installing the requirements:
    python scripts/patch_tf_slim.py
"""
import importlib.util
from pathlib import Path

spec = importlib.util.find_spec("tf_slim")
init = Path(spec.origin)
src = init.read_text()
if "# PATCH_CFO" in src:
    print("already patched")
else:
    init.write_text(src + '''

# PATCH_CFO
from tensorflow.python.ops import control_flow_ops as _cfo
import tensorflow.compat.v1 as _tf1
for _n in ("cond", "case", "while_loop", "switch_case"):
    if not hasattr(_cfo, _n):
        setattr(_cfo, _n, getattr(_tf1, _n))
''')
    print("patched", init)
