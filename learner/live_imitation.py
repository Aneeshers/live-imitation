"""Live imitation on custom CUDA kernels: the method, data rule, two-GPU step and checkpoints of
learner/live_imitation_stock.py, up to 2.7x more BC samples per second on two A40s than our earlier JAX
implementation.

What changes (build the kernels first: bash learner/fast/build.sh CHUNK EXECUTE, on the GPU machine):
- BC microbatches: the image encoder's forward and backward run on custom kernels (learner/fast/csrc/bc.cu: CUTLASS
  fp16 tensor-core convolutions with fp32 accumulation, fused GroupNorm, colour jitter, maxpool and head; a static loss
  scale of 1024 on the activation gradients). The denoiser, its gradients and the optimizer are the same JAX code.
- The optimizer step is replicated on GPU1: the two gradient sums cross over and both GPUs apply the same update, so
  GPU1 starts the next step without a parameter copy. A checksum every 25 steps resyncs GPU1 if the copies ever differ.
- Batches are drawn with the same random rows as Rows.sample, into reused buffers, the images copied on host threads
  without the GIL.
- Robot inference (8 candidates) is one kernel on its own highest-priority stream (learner/fast/csrc/infer.cu), so a
  request never waits behind BC work on GPU0; each new step's weights are packed for it on the GPU.

  python -m learner.live_imitation --run runs/towel_01
"""
from functools import partial
import time

import jax
import jax.numpy as jnp
import numpy as np
from jax.flatten_util import ravel_pytree

from learner import live_imitation_stock as stock, policy, server
from learner.fast import bc
from learner.fast.infer import Infer
from safety import pick

RING = 4
CHECK_EVERY = 25


@partial(jax.jit, static_argnums=0, donate_argnums=4)
def grad(apply, params, batch, key, carry):
    """policy.bc_loss (same random draws) with the encoder on the custom kernels; its gradient and value are added
    into carry = (gradient sums, loss sum)."""
    denoise = apply[1]
    a = batch['actions']
    B, H, D = a.shape
    kt, kn, kj = jax.random.split(key, 3)
    t = jax.random.randint(kt, (B,), 0, policy.T)
    noise = jax.random.normal(kn, a.shape)
    ah = jnp.asarray(policy.ALPHA_HATS)[t, None, None]
    noisy = jnp.sqrt(ah) * a + jnp.sqrt(1 - ah) * noise
    z = bc.encode(params['encoder'], batch['images'], bc.jitter_factors(kj, B))

    def loss(z, p):
        pred = denoise({'params': p}, jnp.concatenate([z, batch['qpos']], -1), noisy.reshape(B, H * D),
                       t[:, None].astype(jnp.float32)).reshape(B, H, D)
        valid = batch['valid'][:, :, None]
        return jnp.mean(jnp.sum((pred - noise) ** 2 * valid, (1, 2)) / jnp.maximum(valid.sum((1, 2)) * D, 1) * (H * D))
    value, (dz, g) = jax.value_and_grad(loss, (0, 1))(z, params['denoiser'])
    sums, total = carry
    return dict(encoder=bc.accumulate(dz, sums['encoder']), denoiser=stock.add(sums['denoiser'], g)), total + value


@jax.jit
def zeros(params):
    return jax.tree_util.tree_map(jnp.zeros_like, params), jnp.zeros((), jnp.float32)


@jax.jit
def checksum(params):
    leaves = jax.tree_util.tree_leaves(params)
    return jnp.stack([sum(jnp.sum(x) for x in leaves), sum(jnp.sum(jnp.abs(x)) for x in leaves)])


class Algorithm(stock.Algorithm):
    def compile(self):
        """Set up the kernels and GPU1's optimizer replica, then compile every step now, not while the robot waits."""
        for dev in (self.gpu0, self.gpu1):
            bc.create(dev, self.args.micro)
        wide = np.full(self.spec['dim'], np.inf, np.float32)   # raw chunks: smoothing and limits on the host
        self.kernel = Infer(self.params, self.H, self.E, self.norm, -wide, wide, wide, self.gpu0)
        self.infer_key = jax.device_put(self.infer_key, jax.devices('cpu')[0])
        self.replica = jax.device_put((self.params, self.opt), self.gpu1)
        self.ring, self.draws = None, 0
        _, unravel = ravel_pytree(zeros(self.params))
        self.ravel, self.unravel = jax.jit(lambda t: ravel_pytree(t)[0]), jax.jit(unravel)

        D, (h, w, c) = self.spec['dim'], self.spec['image_shape']
        q = np.zeros(D, np.float32)
        self.infer(dict(delay=0, smoothing='poly3'), dict(images=np.zeros((h, w, c), np.uint8), qpos=q, anchor=q, start=q, velocity=q))
        m = self.args.micro
        batch = dict(images=np.zeros((m, h, w, c), np.uint8), qpos=np.zeros((m, D), np.float32),
                     actions=np.zeros((m, self.H, D), np.float32), valid=np.ones((m, self.H), np.float32))
        for (params, opt), dev, other in (((self.params, self.opt), self.gpu0, self.gpu1),
                                          (self.replica, self.gpu1, self.gpu0)):
            carry = grad(self.apply, params, jax.device_put(batch, dev), jax.device_put(self.key, dev), zeros(params))
            self.transfer(carry, other)
            jax.block_until_ready((stock.update(params, opt, stock.add(carry[0], carry[0]), 1.), checksum(params)))

    def transfer(self, tree, device):
        """jax.device_put(tree, device) as one copy: the ~130 per-leaf copies take ~20 ms while GPU0 is busy."""
        return self.unravel(jax.device_put(self.ravel(tree), device))

    def infer(self, h, arrays):
        received = time.monotonic()
        with self.gate.inference():
            self.infer_key, key = jax.random.split(self.infer_key)
            t1 = time.monotonic()
            out = self.kernel(arrays['images'], arrays['qpos'], arrays['anchor'], h['delay'], key).astype(np.float64)
            t2 = time.monotonic()
        self.gate.expect(received, h['delay'], self.E, self.spec['rate'])
        out = policy.smooth(out, arrays['anchor'], arrays['velocity'], h['smoothing'], self.spec['rate'])
        actions, ratio = pick(out, arrays['start'], arrays['velocity'], np.asarray(self.spec['bounds']),
                              np.asarray(self.spec['step']), self.spec['rate'], np.asarray(self.spec['accel_limits']))
        ms = lambda a, b: round(1000 * (b - a), 1)
        return actions.astype(np.float32), dict(accel_ratio=ratio, updates=self.updates, timing=dict(
            key_ms=ms(received, t1), kernel_ms=ms(t1, t2), pick_ms=ms(t2, time.monotonic())))

    def sample(self):
        """Rows.sample (the same draw) into one of RING reused buffers; a buffer is refilled RING draws later, long
        after its step copied it to the GPUs."""
        with self.lock:
            rows = self.rows
            idx = np.sort(rows.rng.integers(0, rows.n, self.args.batch))
            if self.ring is None:
                self.ring = [{k: np.empty((self.args.batch,) + v.shape[1:], v.dtype) for k, v in rows.data.items()}
                             for _ in range(RING)]
            out = self.ring[self.draws % RING]
            self.draws += 1
            for k, v in rows.data.items():
                if k == 'images':
                    bc.gather(out[k], v, idx)
                else:
                    np.take(v, idx, axis=0, out=out[k])
        return out

    def step(self, batch):
        m, n0 = self.args.micro, self.args.gpu0_micros
        n = self.args.batch // m
        self.key, *keys = jax.random.split(self.key, n + 1)
        micro = lambda i, dev: jax.device_put({k: v[i * m:(i + 1) * m] for k, v in batch.items()}, dev)

        def gpu1():
            params = self.replica[0]
            c1 = zeros(params)
            for i in range(n0, n):
                c1 = grad(self.apply, params, micro(i, self.gpu1), jax.device_put(keys[i], self.gpu1), c1)
            jax.block_until_ready(c1)
            self.gate.wait()
            return c1, jax.block_until_ready(self.transfer(c1, self.gpu0))

        other = self.pool.submit(gpu1)
        c0 = zeros(self.params)
        for i in range(n0):
            self.gate.wait()
            t0 = time.perf_counter()
            c0 = jax.block_until_ready(grad(self.apply, self.params, micro(i, self.gpu0), keys[i], c0))
            self.gate.timed(time.perf_counter() - t0)
        self.gate.wait()
        c0_on1 = self.transfer(c0, self.gpu1)
        c1, c1_on0 = other.result()
        # the same sum c0 + c1 on both GPUs, so the elementwise update keeps the replica bit-identical; GPU1 runs it
        # while GPU0 runs its own
        self.replica = stock.update(*self.replica, stock.add(c0_on1[0], c1[0]), float(n))
        self.gate.wait()
        self.params, self.opt = stock.update(self.params, self.opt, stock.add(c0[0], c1_on0[0]), float(n))
        self.kernel.install(self.params)
        self.served = self.params
        self.updates += 1
        if self.updates % CHECK_EVERY == 0:
            a, b = np.asarray(checksum(self.params)), np.asarray(checksum(self.replica[0]))
            if not np.array_equal(a, b):
                print('GPU1 replica differs at update %d (%s vs %s): resync' % (self.updates, a, b), flush=True)
                self.replica = jax.device_put((self.params, self.opt), self.gpu1)
        return float(c0[1] + c1_on0[1]) / n

    def restore(self, state):
        super().restore(state)
        self.replica = jax.device_put((self.params, self.opt), self.gpu1)
        self.kernel.install(self.params)


if __name__ == '__main__':
    p = server.parser()
    p.add_argument('--batch', type=int, default=960)
    p.add_argument('--micro', type=int, default=240, help='microbatch rows')
    p.add_argument('--gpu0-micros', type=int, default=2, help='microbatches per step on the inference GPU')
    p.add_argument('--updates', type=int, default=5, help='optimizer steps per block')
    p.add_argument('--min-rows', type=int, default=1)
    server.main(Algorithm, p)
