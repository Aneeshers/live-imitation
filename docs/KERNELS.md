# Kernels: porting the fast learner to other hardware

`learner/live_imitation.py` is `learner/live_imitation_stock.py` with its hot paths on custom CUDA kernels
(`learner/fast/`). The method, data rule, random draws, optimizer and checkpoint format are the same. The kernels were
written and tuned for 2x A40 (sm_86, 84 SMs), CUDA 12, jax 0.4.13. Measured there (batch 960, four microbatches of 240,
two of them on GPU0):

| | stock JAX | kernels |
|---|---|---|
| BC samples/s, trainer alone | ~2,960 | 7,600-8,200 |
| BC samples/s, while serving the robot | ~2,300 | 6,800-7,700 |
| encoder forward + backward, 240 rows | 81 ms | 27 ms |
| inference request, idle GPU | 4.4 ms | 1.7 ms |
| inference round trip while training, p50 | 18.4 ms | 11.8 ms |
| requests over 25 ms while training | 1.9% | 0.7-1.5% |

## Where the time goes

- **Image encoder forward and backward.** The encoder (ResNet-34 with GroupNorm, 3 cameras at 128x128) takes about
  85% of a stock BC microbatch, about 80 of 95 ms for 240 rows on an A40. XLA runs it as cuDNN convolutions with fp32
  activations (TF32 math), with jitter, GroupNorm, ReLU and maxpool as separate memory-bound passes. The denoiser MLP is
  small next to it.
- **Host batch draw.** 960 image rows are ~140 MB; `Rows.sample` copies them on one core, about 130 ms per step.
- **Inference on the training GPU.** GPU0 also serves the robot, one request every `execute / rate` s (200 ms in our
  config). A stock request runs on XLA's stream behind any queued BC work, so the `Gate` keeps GPU0 microbatches out of
  the window before each expected request. Every window shorter than a microbatch is lost to BC: the stock trainer
  drops from about 2,960 to about 2,300 samples/s while serving, and the faster microbatches lose less.
- The stock step also copies all parameters to GPU1 every step, leaf by leaf.

## What the kernels do

**BC encoder** (`csrc/bc.cu`, `csrc/bc_conv.cu`). Convolutions are CUTLASS 2.x implicit GEMMs on fp16 tensor cores with
fp32 accumulation. At startup `bc_create` times every compiled CUTLASS kernel and split-K factor for every layer and
keeps the fastest. Jitter + normalization of the uint8 input, GroupNorm + ReLU, maxpool and the head (Dense, LayerNorm,
tanh) are fused kernels. GroupNorm statistics, weight gradients and the master weights stay fp32; activations and
activation gradients are fp16, with a static loss scale of 1024 (`bc.LOSS_SCALE`) and no overflow detection. Each
direction (~117 launches) is captured once as a CUDA graph.

**Hooking into JAX** (`fast/bc.py`, `live_imitation.grad`). `bc_fwd` and `bc_bwd` are XLA custom-call targets
(`xla_client.register_custom_call_target`, lowered with `jaxlib.hlo_helpers.custom_call`), so they run inside the jitted
microbatch on XLA's stream. `bc.encode` passes the 106 flax encoder leaves in the order of `bc.PATHS`, which must match
the packed layout in `bc.cu`, plus the uint8 images and the jitter factors (`bc.jitter_factors` draws them exactly as
`policy.jitter` does). The leaves are repacked on every call, so the flax parameters are the only weight state. JAX then
computes the denoiser loss and dL/dz, and `bc.accumulate` adds dL/dleaves into the running gradient sums in place
(`operand_output_aliases`). Both calls are `has_side_effect`: the forward leaves its activations in the runtime (one
per device and microbatch size) for the backward.

**Two-GPU step** (`Algorithm.step`). GPU1 keeps a replica of the parameters and optimizer state. The GPUs exchange
gradient sums (raveled, one copy each way) and both apply the same update to the same sum, so GPU1 starts the next step
without a parameter copy. Every 25 steps a checksum compares the copies and resyncs GPU1 if they differ.

**Batch gather** (`Algorithm.sample`, `bc.gather`). The same rows as `Rows.sample`, into one of 4 reused buffers; the
images are copied by 8 C threads with the GIL released (about 23 ms per 960 rows), so request threads keep running.

**Inference** (`csrc/infer.cu`, `fast/infer.py`). One request (`policy.candidates`, 8 candidates) is one persistent
cooperative kernel: one 256-thread block per SM, phases separated by a software grid barrier. It runs the stem, 32
fused 3x3 convs (GroupNorm + ReLU fused into the input staging, 1x1 projections as extra K), the head, then 10 DDIM
steps of the denoiser, where the 8 candidates fill the N = 8 of an `mma.m16n8k16` tile. It runs on its own
highest-priority stream as a CUDA graph, so a request never waits behind BC work. After every optimizer step
`Infer.install` packs the weights on the GPU (fp16 16x16 tiles in MMA fragment order, laid out for the tile configs)
and copies them in stream order. The rollout key is split on the CPU exactly as `policy.ddim` splits it. The kernel
returns raw chunks; smoothing and the chunk filter run on the host as in the stock learner.

## What is fixed and what is hardware-specific

Fixed on every GPU: 3 cameras at 128x128, the `networks.Encoder` architecture and leaf names, 14 action dimensions,
8 candidates, 10 DDIM steps, denoiser width 512 with 3 blocks, chunk <= 10. Changing these means editing `bc.cu`,
`bc.PATHS`, `infer.cu` and `infer.entries`, or using the stock learner.

| Hardware-specific | Where |
|---|---|
| target architecture | `ARCH=sm_86` in `build.sh` |
| CUTLASS conv instantiations (Sm80 tensor ops, tiles, stages) | `kKernels` lists in `bc_conv.cu` |
| inference tile configs, tuned on an A40 | `infer_tune.h` |
| shared memory per block <= 99 KB (the sm_86/sm_89 limit) | `static_assert`s in `infer.cu` |
| sm_80+ PTX: `cp.async` with L2 hints, `mma.m16n8k16`, `ldmatrix` | `infer.cu` |
| grid = SM count; the denoiser phases assume >= 64 blocks | `rt_create`, `Den` in `infer.cu` |
| the custom-call API of jax 0.4.13 | `fast/bc.py` |

## Porting

**Rebuild** on the target machine: `ARCH=sm_XX bash learner/fast/build.sh CHUNK EXECUTE` (about 2 minutes;
`NVCC`, `CUTLASS_DIR` optional). It writes `learner/fast/build/libbc.so` and `libinfer_h<CHUNK>e<EXECUTE>.so`, with
compiler logs in `build/*.log`. Rebuild when chunk or execute in `configs/policy.json` changes.

- **Other Ampere/Ada** (A10, A6000, RTX 30/40, L40). Set `ARCH` and rebuild; the BC convolutions retune at startup.
  Re-tune `infer_tune.h` if the SM count is far from 84. With **fewer than 64 SMs** (e.g. RTX 3070, A30, L4) the
  denoiser phases skip work and return wrong actions silently: make `Den`'s phases loop over work items as the conv
  phases do (`item += gridDim.x`). GeForce cards run fp16 MMA with fp32 accumulation at half rate, so expect less gain,
  and smaller memory may need a smaller `--micro`.
- **A100 / H100** (`ARCH=sm_80` / `sm_90`). Compiles unchanged. These allow 163 / 227 KB of shared memory per block,
  so raise the 99 KB asserts and try larger tiles and more CUTLASS stages. The kernels use `mma.sync`, which leaves
  Hopper's wgmma/TMA unused; CUTLASS 3.x Hopper convolutions are a larger rewrite. Time the stock learner there
  first, since cuDNN may close part of the gap.
- **One GPU.** The learner takes `jax.devices()[:2]`. Put all microbatches on GPU0 (`--gpu0-micros` = batch / micro)
  and delete the GPU1 parts of `step`, `compile` and `restore` (the replica, its update, the checksum). Keep a
  microbatch well under the request period so the gate finds room for it.
- **Turing and older** (T4, RTX 20). No `cp.async` or `m16n8k16`; use the stock learner.
- **AMD (ROCm).** The stock learner runs on a ROCm build of JAX; the kernels are CUDA-only (CUTLASS, CuTe, inline PTX).
  `hipify-perl` converts the plain kernels (jitter, GroupNorm, maxpool, head, gather, streams, graphs); the
  convolutions go to MIOpen or composable_kernel; the inference MMAs become MFMA intrinsics with a different fragment
  layout, so `infer.frag` changes too. Register the custom calls with `platform='ROCM'` and lower for `'rocm'`. Port
  the BC encoder first (most of the gain) and keep JAX inference unless latency is a problem.
- **Newer JAX** replaces this custom-call API with `jax.ffi`: wrap `bc_fwd`/`bc_bwd` as FFI handlers with the same
  buffer order and aliasing.

**Re-tuning the inference tiles.** Each kind `K0`-`K9` in `infer_tune.h` is one conv shape: `TH, TW` (output pixel
tile), `COT` (output channels per work item), `KS` (split of Cin), `WM, WN, WK` (warp grid). A config compiles when
`WM*WN*WK == 8`, `TH` and `TW` divide the output size, `TH*TW` is a multiple of 8, `COT` is a multiple of 16 that divides
Cout/4 (one GroupNorm group), Cin/`KS` is a multiple of 16, `COT/16` is divisible by `WM`, `TH*TW/8` by `WN`, and the
shared memory fits. Keep `(COT/16/WM) * (TH*TW/8/WN) <= 8` to avoid register spills. The packer reads `COT` and `KS`
back from the library, so the weight layout follows the header. The phases are separated by grid barriers, so tune
one kind at a time: edit the header, rebuild (or compile only `infer.cu` with the nvcc line in `build.sh`), and time
the kernel with check 2 below, idle and under BC load. On GPUs with more SMs, prefer configs with at least one work item
per SM, `(HO/TH)*(HO/TW)*(Cout/COT)*KS`. For BC, add instantiations to the `kKernels` lists in `bc_conv.cu`; the
startup autotuner picks them up.

**With a coding agent.** An agentic coding assistant running on the GPU machine can do most of a port. Give it the
reference (`policy.py`: `bc_loss`, `jitter`, `candidates`; `networks.py`; `live_imitation_stock.py`), the fixed
interfaces (the custom-call buffer order, `bc.PATHS`, `infer.entries`), the target's details (`nvidia-smi` or
`rocminfo`, compiler version, SM count, shared memory per block), and the four checks below with their thresholds as
acceptance criteria, with the table above as the speed to beat. Have it work on a copy of `learner/fast/`, change one
thing at a time (build, check numerics, then time), and report per-group gradient errors and timings. Do not let it
loosen the thresholds or edit the checks.

## Verifying a port

Run from the repository root on the GPU machine with `PYTHONPATH=. XLA_PYTHON_CLIENT_PREALLOCATE=false`, on a run with
a checkpoint, `norm.json` and successful episodes:

```python
import json, pathlib, threading, time
from argparse import Namespace
import jax, numpy as np
from flax import serialization, traverse_util
from episode import load
from learner import policy, live_imitation as fast, live_imitation_stock as stock
from learner.data import Rows, bc_rows
from learner.fast import bc
from learner.fast.infer import Infer

run = pathlib.Path('runs/towel_01')
spec, norm = (json.loads((run / f).read_text()) for f in ('spec.json', 'norm.json'))
H, E, D = spec['chunk'], spec['execute'], spec['dim']
_, apply = policy.create(jax.random.PRNGKey(0), H, D, spec['image_shape'])
params = jax.device_put(serialization.msgpack_restore((run / 'checkpoint.msgpack').read_bytes())['params'])
files = [json.loads(l)['file'] for l in open(run / 'episodes.jsonl')]
ep = load(run / 'episodes' / files[0])
```

**1. Gradients**, one microbatch, same rows and key. On the A40s every encoder group has cosine >= 0.9997 and the loss
agrees to about 1e-4. For the noise floor, run the stock line again under `jax.default_matmul_precision('float32')`:
JAX's own TF32-vs-fp32 relative error is about 0.015-0.02, and a port should be of the same order.

```python
rows = Rows(0)
for f in files:
    e = load(run / 'episodes' / f)
    if e['attrs']['outcome'] == 'success' and e['human'].any():
        rows.add(bc_rows(e, norm, H))
batch, key = jax.device_put(rows.sample(240)), jax.random.PRNGKey(1)
bc.create(jax.devices()[0], 240)
l0, g0 = stock.grad(apply, params, batch, key)
g1, l1 = fast.grad(apply, params, batch, key, fast.zeros(params))

def group(path):
    if path[0] == 'denoiser':
        return 'denoiser'
    if path[1].startswith('ResNetBlock_'):
        return 'stage%d' % (1 + sum(int(path[1][12:]) >= i for i in (3, 7, 13)))
    return 'stem' if path[1] == 'Conv_0' else 'head'

def groups(g):
    out = {}
    for path, v in traverse_util.flatten_dict(jax.device_get(g)).items():
        out.setdefault(group(path), []).append(np.ravel(v))
    return {k: np.concatenate(v) for k, v in out.items()}

a, b = groups(g0), groups(g1)
for k in a:
    print('%-9s cosine %.5f  rel. error %.4f' % (k, a[k] @ b[k] / np.linalg.norm(a[k]) / np.linalg.norm(b[k]),
                                                 np.linalg.norm(a[k] - b[k]) / np.linalg.norm(a[k])))
print('loss %.5f %.5f' % (l0, l1))
```

**2. Inference actions**, the kernel against `policy.candidates` with the same key, on trained weights. On the A40s
every action agrees to within 4e-4 rad. An error confined to some candidates points to a work split, such as the 64-block
limit above.

```python
c = [jax.numpy.asarray(norm[f][s], jax.numpy.float32)
     for f, s in (('action', 'mean'), ('action', 'std'), ('qpos', 'mean'), ('qpos', 'std'))]
wide = np.full(D, np.inf, np.float32)
kernel = Infer(params, H, E, norm, -wide, wide, wide, jax.devices()[0])
err, ms = 0., []
for i in range(len(ep['qpos'])):
    img, q, key = ep['image'][i], ep['qpos'][i].astype(np.float32), jax.random.PRNGKey(i)
    for delay in (0, 1):
        ref = policy.candidates(apply, params, img, q, q, delay, key, c, None, None, None, K=8, H=H, E=E)
        t = time.perf_counter()
        out = kernel(img, q, q, delay, jax.device_put(key, jax.devices('cpu')[0]))
        ms.append(1e3 * (time.perf_counter() - t))
        err = max(err, np.abs(np.asarray(ref) - out).max())
print('max action difference %.2e rad, kernel call p50 %.2f ms' % (err, np.median(ms)))
```

**3. Loss curves.** With the same seed and episodes, both learners start from the same initialization and draw the
same batches and keys. Run each in its own process for 60 blocks (300 updates) from scratch, and run the stock learner
twice: GPU training is not bitwise deterministic, so the second stock run is the control. The first blocks should
agree to about 1e-4 relative, and the fast-vs-stock gap should be no larger than the stock-vs-stock gap.

```python
def learner(module):
    args = Namespace(seed=0, batch=960, micro=240, gpu0_micros=2, updates=5, min_rows=1, candidates=8)
    algo = module.Algorithm(spec, norm, args)
    for f in files:
        algo.add(f, load(run / 'episodes' / f))
    return algo

algo = learner(fast)   # or stock
np.save('losses_fast.npy', [algo.train_block()['loss'] for _ in range(60)])
```

**4. Throughput and latency**, alone and while a thread sends requests paced like the robot's. Skip the first blocks
and repeat runs (they vary by ~5%). This times the learner side only; with a real robot, the actor also reports the
socket, and each reply's `timing` field (key, kernel, filter) breaks down a slow request.

```python
algo = learner(fast)
print('alone', np.median([algo.train_block()['samples_per_s'] for _ in range(40)][5:]))
lat = []
def robot(n=600, period=E / spec['rate']):
    for i in range(n):
        j, t = i % len(ep['qpos']), time.monotonic()
        q = ep['qpos'][j].astype(np.float32)
        algo.infer(dict(delay=1, smoothing='poly3'),
                   dict(images=ep['image'][j], qpos=q, anchor=q, start=q, velocity=np.zeros_like(q)))
        lat.append(1e3 * (time.monotonic() - t))
        time.sleep(max(0., t + period - time.monotonic()))
thread = threading.Thread(target=robot)
thread.start()
rates = []
while thread.is_alive():
    rates.append(algo.train_block()['samples_per_s'])
print('serving', np.median(rates[5:]), 'infer p50 %.1f p99 %.1f ms' % tuple(np.percentile(lat, [50, 99])))
```

## When not to bother

`learner/live_imitation_stock.py` is the same method in plain JAX and runs wherever JAX does. While serving it trains at
less than half the speed, so the policy improves more slowly between episodes, and its inference takes about twice as
long. If your GPUs are far from an A40, your task changes the fixed shapes above, or you are changing the network,
use the stock learner, and port the kernels once BC throughput is what limits a session.
