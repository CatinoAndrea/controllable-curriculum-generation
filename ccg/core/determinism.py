"""GPU math settings for the pinned JAX runtime. Configure before importing JAX.
"""
import os
import shlex
import sys

XLA_FLAGS = '--xla_gpu_deterministic_ops=true --xla_gpu_autotune_level=0'
WORKSPACE = ':4096:8'


def configure():
    os.environ.setdefault("JAX_PLATFORMS", "cuda")
    if os.environ["JAX_PLATFORMS"] not in ("cuda", "cpu"):
        raise ValueError("Set JAX_PLATFORMS=cuda or cpu")
    if os.environ.get('JAX_PLATFORMS') == 'cpu':
        return {'backend':'cpu','gpu_determinism':'not_applicable'}
    mode = os.environ.get('CCG_GPU_MATH', 'frozen')
    if mode == 'standard':
        return {'backend': 'cuda', 'gpu_math': mode}
    if mode != 'frozen':
        raise ValueError('CCG_GPU_MATH must be frozen or standard')
    original = os.environ.get('XLA_FLAGS', '').strip()
    tokens = shlex.split(original)
    missing = []
    for required in XLA_FLAGS.split():
        name = required.split('=')[0]
        matches = [t for t in tokens if t.split('=')[0] == name]
        if matches and matches != [required]:
            raise RuntimeError('Conflicting/duplicate deterministic XLA flag: '+name)
        if not matches:
            missing.append(required)
    workspace = os.environ.get('CUBLAS_WORKSPACE_CONFIG', WORKSPACE)
    if workspace != WORKSPACE:
        raise RuntimeError('CUBLAS_WORKSPACE_CONFIG must be '+WORKSPACE)
    # Preserve unrelated flag quoting instead of splitting and rejoining it.
    effective = dict(XLA_FLAGS=' '.join(filter(None,[original,*missing])), CUBLAS_WORKSPACE_CONFIG=workspace)
    if any(os.environ.get(k) != v for k, v in effective.items()):
        if 'jax' in sys.modules or 'jaxlib' in sys.modules:
            raise RuntimeError('Deterministic GPU math must be configured before JAX import')
        os.environ.update(effective)
    return effective
