"""ctypes bindings of csrc/infer.cu: one inference request (policy.candidates with 8 candidates) as one kernel on its
own highest-priority CUDA stream, so it never queues behind BC work on the same GPU.

The kernel reads one packed weight blob: matrices as fp16 16x16 tiles in mma.m16n8k16 A-fragment order (32 lanes x 8
halves = 512 B per tile), ordered so that each work item of the tuned tile config reads one contiguous run; vectors
fp32.
`pack` builds it from the flax parameters on the GPU (one jitted function), and `install` copies it into the kernel's
blob in stream order. The rollout key is split exactly as policy.ddim splits it, on the CPU, so the key stream is the
same as the JAX path's (normals drawn on the CPU may differ from the GPU's in the last bit).
"""
import ctypes
from functools import partial
from pathlib import Path
import threading

import jax
import jax.numpy as jnp
import numpy as np

from learner import policy

K = 8
CONVS = {'K0': (64, 64, 0), 'K1': (64, 128, 0), 'K2': (128, 128, 64), 'K3': (128, 128, 0), 'K4': (128, 256, 0),
         'K5': (256, 256, 128), 'K6': (256, 256, 0), 'K7': (256, 512, 0), 'K8': (512, 512, 256), 'K9': (512, 512, 0)}


def load(H, E):
    lib = ctypes.CDLL(str(Path(__file__).resolve().parent / 'build' / ('libinfer_h%de%d.so' % (H, E))))
    lib.rt_create.restype, lib.rt_create.argtypes = ctypes.c_void_p, [ctypes.c_int, ctypes.c_size_t, ctypes.c_void_p]
    lib.rt_install.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    lib.rt_run.argtypes = [ctypes.c_void_p] * 6
    lib.rt_error.restype = ctypes.c_char_p
    return lib


def frag(a):
    """(..., 16, 16) [m][k] -> (..., 32, 8): the A-fragment of each lane."""
    g, t = np.arange(32) // 4, np.arange(32) % 4
    rows = np.stack([g, g, g + 8, g + 8, g, g, g + 8, g + 8], 1)
    cols = np.stack([2 * t, 2 * t + 1, 2 * t, 2 * t + 1, 2 * t + 8, 2 * t + 9, 2 * t + 8, 2 * t + 9], 1)
    return a[..., rows, cols].astype(jnp.float16)


def tiles(a, m=None, k=None):
    """(rows, cols) zero-padded to (m, k) -> fragments of its (m/16, k/16) tiles."""
    m, k = m or a.shape[0], k or a.shape[1]
    a = jnp.pad(a, ((0, m - a.shape[0]), (0, k - a.shape[1])))
    return frag(a.reshape(m // 16, 16, k // 16, 16).transpose(0, 2, 1, 3))


def conv(w, kind, tile, proj=None):
    """3x3 filter (3, 3, Cin, Cout) [+ fused 1x1 projection] -> fragments in the work-item order of the tile config."""
    CIN, COUT, PCIN = CONVS[kind]
    COT, KS = tile[kind]
    CT, MT, NCT = CIN // KS // 16, COT // 16, COUT // COT
    a = w.reshape(9, KS, CT, 16, NCT, MT, 16).transpose(4, 1, 5, 0, 2, 6, 3).reshape(NCT, KS, MT, 9 * CT, 16, 16)
    if proj is None:
        return [frag(a)]
    PKS = KS if PCIN % (16 * KS) == 0 else 1
    PCT = PCIN // PKS // 16
    b = proj.reshape(PKS, PCT, 16, NCT, MT, 16).transpose(3, 0, 4, 1, 5, 2).reshape(NCT, PKS, MT, PCT, 16, 16)
    return [frag(a), frag(b)]


def entries(enc, den, consts, tile, H):
    """The 130 blob entries of csrc/infer.cu (rt_create) from the encoder and denoiser parameters."""
    out = [None] * 130
    stem = jnp.pad(enc['Conv_0']['kernel'].reshape(7, 63, 64).transpose(2, 0, 1), ((0, 0), (0, 0), (0, 1)))
    out[0] = tiles(stem.reshape(64, 7 * 64))
    for i in range(16):
        stage, first = (0 if i < 3 else 1 if i < 7 else 2 if i < 13 else 3), i in (3, 7, 13)
        k1 = 'K0' if stage == 0 else 'K%d' % (3 * stage - 2 if first else 3 * stage)
        k2 = 'K0' if stage == 0 else 'K%d' % (3 * stage - 1 if first else 3 * stage)
        b = enc['ResNetBlock_%d' % i]
        out[1 + 2 * i] = conv(b['Conv_0']['kernel'], k1, tile)[0]
        main = conv(b['Conv_1']['kernel'], k2, tile, b['Conv_2']['kernel'] if first else None)
        out[2 + 2 * i] = main[0]
        if first:
            out[33 + stage - 1] = main[1]
        for j in range(2):
            out[36 + 2 * i + j] = b['GroupNorm_%d' % j]['scale']
            out[69 + 2 * i + j] = b['GroupNorm_%d' % j]['bias']
    out[68], out[101] = enc['GroupNorm_0']['scale'], enc['GroupNorm_0']['bias']
    out[102] = enc['Dense_0']['kernel'].astype(jnp.float16)
    out[103], out[104], out[105] = enc['Dense_0']['bias'], enc['LayerNorm_0']['scale'], enc['LayerNorm_0']['bias']
    # networks.Denoiser: Dense_2 reads [x (14H), obs (526), time (256)]; block b is LayerNorm_b, Dense_3+2b, Dense_4+2b
    CH = 14 * H
    CHP = (CH + 15) // 16 * 16
    Wd, bd = den['Dense_2']['kernel'], den['Dense_2']['bias']
    out[106] = tiles(Wd[:CH].T, 512, CHP)
    out[107] = tiles(Wd[CH:CH + 526].T, 512, 544)
    for b in range(3):
        d0, d1, ln = den['Dense_%d' % (3 + 2 * b)], den['Dense_%d' % (4 + 2 * b)], den['LayerNorm_%d' % b]
        out[108 + b], out[111 + b] = tiles(d0['kernel'].T), tiles(d1['kernel'].T)
        out[115 + b], out[118 + b], out[122 + b], out[125 + b] = d0['bias'], d1['bias'], ln['scale'], ln['bias']
    out[114] = tiles(den['Dense_9']['kernel'].T, CHP, 512)
    out[121] = jnp.pad(den['Dense_9']['bias'], (0, CHP - CH))
    f = 2 * jnp.pi * jnp.arange(policy.T, dtype=jnp.float32)[:, None] * den['fourier'][:, 0]
    cond = jnp.concatenate([jnp.cos(f), jnp.sin(f)], -1) @ den['Dense_0']['kernel'] + den['Dense_0']['bias']
    cond = jax.nn.swish(cond) @ den['Dense_1']['kernel'] + den['Dense_1']['bias']
    out[128] = cond @ Wd[CH + 526:] + bd
    out[129] = consts
    return out


def pack(enc, den, consts, tile, H):
    """The blob as uint16, each entry padded to 256 bytes."""
    parts = []
    for e in entries(enc, den, consts, tile, H):
        u = jax.lax.bitcast_convert_type(e if e.dtype == jnp.float16 else e.astype(jnp.float32), jnp.uint16).reshape(-1)
        parts += [u, jnp.zeros(-len(u) % 128, jnp.uint16)]
    return jnp.concatenate(parts)


def noise(key, shape):
    """The normals of policy.ddim for `key`: x_T, then one per step (t = T-1 .. 0)."""
    key, k = jax.random.split(key)
    xT = jax.random.normal(k, shape)
    zs = []
    for _ in range(policy.T):
        key, k = jax.random.split(key)
        zs.append(jax.random.normal(k, shape))
    return xT, jnp.stack(zs)


class Infer:
    """The inference kernel on `device` for chunk H, execute E; norm: the run's statistics; lo, hi, step: limits (pass
    inf to get the raw chunks)."""
    def __init__(self, params, H, E, norm, lo, hi, step, device):
        self.lib, self.H, self.E, self.device = load(H, E), H, E, device
        self.qpos = [np.asarray(norm['qpos'][k], np.float32) for k in ('mean', 'std')]
        c = np.zeros(256, np.float32)
        c[:policy.T] = policy.ALPHA_HATS
        for off, v in ((16, norm['action']['mean']), (32, norm['action']['std']), (48, lo), (64, hi), (80, step)):
            c[off:off + len(v)] = v
        c[128:128 + E * E] = np.eye(E).reshape(-1)   # raw chunks: the learner smooths them on the host
        tile = {k: (self.lib.rt_tile(i, 0), self.lib.rt_tile(i, 1)) for i, k in enumerate(CONVS)}
        self.pack = jax.jit(partial(pack, consts=jax.device_put(c, device), tile=tile, H=H))
        shapes = jax.eval_shape(partial(entries, consts=c, tile=tile, H=H), params['encoder'], params['denoiser'])
        sizes = [-(-int(np.prod(e.shape)) * e.dtype.itemsize // 256) * 256 for e in shapes]
        offsets = np.cumsum([0] + sizes[:-1]).astype(np.int64)
        self.h = self.lib.rt_create(device.id, sum(sizes), offsets.ctypes.data)
        if not self.h:
            raise RuntimeError('fast infer: ' + self.lib.rt_error().decode())
        self.noise = jax.jit(partial(noise, shape=(K, H, len(lo))))
        self.out = np.empty((K, E, len(lo)), np.float32)
        self.lock = threading.Lock()
        self.install(params)

    def install(self, params):
        blob = jax.block_until_ready(self.pack(params['encoder'], params['denoiser']))
        with self.lock:
            self.check(self.lib.rt_install(self.h, blob.unsafe_buffer_pointer()))

    def __call__(self, images, qpos, anchor, delay, key):
        """(K, E, D) physical candidate chunks, as policy.candidates; `key` lives on the CPU."""
        xT, zs = (np.asarray(x) for x in self.noise(key))
        state = np.concatenate([(qpos - self.qpos[0]) / self.qpos[1], anchor, [delay]]).astype(np.float32)
        images = np.ascontiguousarray(images)
        with self.lock:
            self.check(self.lib.rt_run(self.h, images.ctypes.data, state.ctypes.data, xT.ctypes.data, zs.ctypes.data,
                                       self.out.ctypes.data))
            return self.out.copy()

    def check(self, code):
        if code:
            raise RuntimeError('fast infer: ' + self.lib.rt_error().decode())
