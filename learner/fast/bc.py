"""JAX bindings of csrc/bc.cu: the image encoder's forward and backward of one BC microbatch as XLA custom calls, so
they run inside the jitted microbatch on XLA's stream. The encoder weights are the flax leaves themselves; the
backward adds dL/dleaves into the running gradient sums in place.
"""
import ctypes
from functools import lru_cache
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from flax import traverse_util
from jax import core
from jax._src.lib.mlir import ir
from jax.interpreters import mlir
from jax.lib import xla_client
from jaxlib.hlo_helpers import custom_call

from learner import policy

LOSS_SCALE = 1024.
LIB = ctypes.CDLL(str(Path(__file__).resolve().parent / 'build' / 'libbc.so'))
LIB.bc_create.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_float]
LIB.bc_gather_rows.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_int]

# the order of the packed parameter layout in csrc/bc.cu
PATHS = (['Conv_0/kernel'] + ['ResNetBlock_%d/Conv_%d/kernel' % (i, j) for i in range(16) for j in (0, 1)]
         + ['ResNetBlock_%d/Conv_2/kernel' % i for i in (3, 7, 13)]
         + ['ResNetBlock_%d/GroupNorm_%d/%s' % (i, j, k) for i in range(16) for j in (0, 1) for k in ('scale', 'bias')]
         + ['GroupNorm_0/scale', 'GroupNorm_0/bias', 'Dense_0/kernel', 'Dense_0/bias', 'LayerNorm_0/scale',
            'LayerNorm_0/bias'])


def _capsule(fn):
    new = ctypes.pythonapi.PyCapsule_New
    new.restype, new.argtypes = ctypes.py_object, [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p]
    return new(ctypes.cast(fn, ctypes.c_void_p).value, b'xla._CUSTOM_CALL_TARGET', None)


for _name in ('bc_fwd', 'bc_bwd'):
    xla_client.register_custom_call_target(_name.encode(), _capsule(getattr(LIB, _name)), platform='CUDA')


def create(device, rows):
    """The runtime for microbatches of `rows` on `device` (autotuned on creation, a few seconds)."""
    if LIB.bc_create(device.id, rows, LOSS_SCALE):
        raise RuntimeError('fast bc: runtime creation failed on device %d' % device.id)


def leaves(tree):
    return [traverse_util.flatten_dict(tree, sep='/')[p] for p in PATHS]


def with_leaves(tree, values):
    return traverse_util.unflatten_dict(dict(traverse_util.flatten_dict(tree, sep='/'), **dict(zip(PATHS, values))),
                                        sep='/')


@lru_cache(None)
def primitives(rows):
    f32 = lambda shape: ir.RankedTensorType.get(list(shape), ir.F32Type.get())
    # has_side_effect: the forward leaves its activations in the runtime for the backward, so neither may be dropped
    fwd = core.Primitive('fast_bc_fwd_%d' % rows)
    fwd.def_abstract_eval(lambda *args: core.ShapedArray((rows, 512), jnp.float32))
    mlir.register_lowering(fwd, lambda ctx, *args: custom_call(
        b'bc_fwd', [f32((rows, 512))], list(args), backend_config=str(rows), has_side_effect=True), platform='cuda')
    bwd = core.Primitive('fast_bc_bwd_%d' % rows)
    bwd.multiple_results = True
    bwd.def_abstract_eval(lambda dz, *sums: [core.ShapedArray(s.shape, jnp.float32) for s in sums])
    mlir.register_lowering(bwd, lambda ctx, dz, *sums: custom_call(
        b'bc_bwd', [f32(s.type.shape) for s in sums], [dz] + list(sums), backend_config=str(rows), has_side_effect=True,
        operand_output_aliases={1 + i: i for i in range(len(sums))}), platform='cuda')
    return fwd, bwd


def jitter_factors(key, B, strength=policy.JITTER, cameras=3):
    """The draws of policy.jitter for `key` (same splits and shapes), packed (B, cameras, 4): brightness, contrast and
    saturation factors and the hue angle."""
    b, c, s, h = strength
    kb, kc, ks, kh = jax.random.split(key, 4)
    u = lambda k, a: jax.random.uniform(k, (B, 1, 1, cameras, 1), minval=1 - a, maxval=1 + a).reshape(B, cameras)
    th = 2 * jnp.pi * jax.random.uniform(kh, (B, 1, 1, cameras), minval=-h, maxval=h).reshape(B, cameras)
    return jnp.stack([u(kb, b), u(kc, c), u(ks, s), th], -1)


def encode(params, images, jitter):
    """networks.Encoder on uint8 images (B, 128, 128, 9) after policy.jitter with these factors -> z (B, 512)."""
    return primitives(images.shape[0])[0].bind(*leaves(params), images, jitter)


def accumulate(dz, sums):
    """sums + dL/dparams of the last `encode` on this device, given dL/dz."""
    return with_leaves(sums, primitives(dz.shape[0])[1].bind(dz, *leaves(sums)))


def gather(out, table, idx, threads=8):
    """out[:] = table[idx] for C-contiguous arrays, copied on host threads without the GIL."""
    row = np.uint64(table[0].nbytes)
    dst = np.uint64(out.ctypes.data) + np.arange(len(idx), dtype=np.uint64) * row
    src = np.uint64(table.ctypes.data) + idx.astype(np.uint64) * row
    LIB.bc_gather_rows(dst.ctypes.data, src.ctypes.data, len(idx), int(row), threads)
