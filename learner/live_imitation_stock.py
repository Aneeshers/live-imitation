"""Live imitation, stock JAX on two GPUs: diffusion-policy BC trained from scratch while the robot collects
(HG-DAgger data rule). learner/live_imitation.py is the same method with custom CUDA kernels (up to 2.7x faster than
our earlier JAX implementation).

BC targets are the human rows of committed successful episodes: human-started demos, takeover segments and
hands-free replays of human demos. Rows the policy executed are never targets. The robot always runs the latest
weights.

Two-GPU step (GPU0 also serves the robot). Each optimizer step of --batch rows is split into microbatches: GPU0 runs
--gpu0-micros of them one at a time and never starts one while an inference request is in flight, or when the next
expected request (every `execute` ticks) would arrive before it finishes; GPU1 runs the rest from a parameter copy at
the same time. The gradient is the mean over all rows, applied once, and the new weights are published to inference
only after the whole step. Batches are drawn on a host thread while the previous step runs.

  python -m learner.live_imitation_stock --run runs/towel_01
"""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from functools import partial
import threading
import time

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import serialization

from learner import policy, server
from learner.data import Rows, bc_rows
from safety import pick

TX = policy.optimizer()


class Gate:
    """Inference holds the gate; BC microbatches on the inference GPU wait for it, and also do not start inside the
    window before the next expected request."""
    def __init__(self, guard=.005, expire=.06):
        self.cv = threading.Condition()
        self.active, self.expected, self.micro, self.gap = 0, None, 0., 1.
        self.guard, self.expire = guard, expire

    @contextmanager
    def inference(self):
        with self.cv:
            self.active += 1
            self.expected = None
        try:
            yield
        finally:
            with self.cv:
                self.active -= 1
                self.cv.notify_all()

    def expect(self, received, delay, E, rate):
        """The robot asks again when its queue is down to the prefetch: E ticks after a prefetched request, and about
        one tick less after the first request of a policy segment (delay 0), whose chunk starts at the next tick."""
        with self.cv:
            self.gap = (E - (delay == 0)) / rate
            self.expected = received + self.gap

    def wait(self):
        with self.cv:
            while True:
                if self.active:
                    self.cv.wait()
                    continue
                now = time.monotonic()
                if self.expected is None or now >= self.expected + self.expire:
                    self.expected = None
                    return
                # a microbatch slower than the gap between requests still gets to run (and delays one request)
                if now < self.expected - min(self.micro, .8 * self.gap) - self.guard:
                    return
                self.cv.wait(self.expected + self.expire - now)

    def timed(self, seconds):
        self.micro = max(seconds, .98 * self.micro)


@partial(jax.jit, static_argnums=0)
def grad(apply, params, batch, key):
    return jax.value_and_grad(lambda p: policy.bc_loss(apply, p, batch, key))(params)


@jax.jit
def add(a, b):
    return jax.tree_util.tree_map(jnp.add, a, b)


@jax.jit
def update(params, opt, grads, count):
    grads = jax.tree_util.tree_map(lambda g: g / count, grads)
    new_params, new_opt = {}, {}
    for k in params:
        u, new_opt[k] = TX[k].update(grads[k], opt[k], params[k])
        new_params[k] = optax.apply_updates(params[k], u)
    return new_params, new_opt


class Algorithm:
    def __init__(self, spec, norm, args):
        self.spec, self.norm, self.args = spec, norm, args
        self.H, self.E, D = spec['chunk'], spec['execute'], spec['dim']
        self.gpu0, self.gpu1 = jax.devices()[:2]
        params, self.apply = policy.create(jax.random.PRNGKey(args.seed), self.H, D, spec['image_shape'])
        self.params = jax.device_put(params, self.gpu0)
        self.opt = jax.device_put({k: TX[k].init(params[k]) for k in params}, self.gpu0)
        self.served = self.params
        self.key = jax.random.PRNGKey(args.seed + 1)
        self.infer_key = jax.device_put(jax.random.PRNGKey(args.seed + 2), self.gpu0)
        self.consts = jax.device_put(dict(
            norm=tuple(jnp.asarray(norm[f][s], jnp.float32) for f, s in
                       (('action', 'mean'), ('action', 'std'), ('qpos', 'mean'), ('qpos', 'std'))),
            lo=jnp.asarray(spec['bounds'], jnp.float32)[:, 0], hi=jnp.asarray(spec['bounds'], jnp.float32)[:, 1],
            step=jnp.asarray(spec['step'], jnp.float32)), self.gpu0)
        self.rows = Rows(args.seed)
        self.updates = 0
        self.gate = Gate()
        self.lock = threading.Lock()
        self.pool = ThreadPoolExecutor(2)
        self.next_batch = None
        self.compile()

    def compile(self):
        """Compile inference and both GPUs' BC steps now, not while the robot waits for a chunk."""
        D, (h, w, c) = self.spec['dim'], self.spec['image_shape']
        q = np.zeros(D, np.float32)
        self.infer(dict(delay=0, smoothing='poly3'), dict(images=np.zeros((h, w, c), np.uint8), qpos=q, anchor=q,
                                                             start=q, velocity=q))
        m = self.args.micro
        batch = dict(images=np.zeros((m, h, w, c), np.uint8), qpos=np.zeros((m, D), np.float32),
                     actions=np.zeros((m, self.H, D), np.float32), valid=np.ones((m, self.H), np.float32))
        for dev in (self.gpu1, self.gpu0):
            _, g = grad(self.apply, jax.device_put(self.params, dev), jax.device_put(batch, dev), jax.device_put(self.key, dev))
            g = add(g, g)
        jax.block_until_ready(update(self.params, self.opt, g, 1.))

    def add(self, name, ep):
        if ep['attrs']['outcome'] == 'success' and ep['human'].any():
            with self.lock:
                self.rows.add(bc_rows(ep, self.norm, self.H))

    def infer(self, h, arrays):
        received = time.monotonic()
        with self.gate.inference():
            c = self.consts
            self.infer_key, key = jax.random.split(self.infer_key)
            out = policy.candidates(self.apply, self.served, arrays['images'], arrays['qpos'], arrays['anchor'],
                                    h['delay'], key, c['norm'], None, None, None, K=self.args.candidates, H=self.H, E=self.E)
            out = np.asarray(out, np.float64)
        self.gate.expect(received, h['delay'], self.E, self.spec['rate'])
        out = policy.smooth(out, arrays['anchor'], arrays['velocity'], h['smoothing'], self.spec['rate'])
        actions, ratio = pick(out, arrays['start'], arrays['velocity'], np.asarray(self.spec['bounds']),
                              np.asarray(self.spec['step']), self.spec['rate'], np.asarray(self.spec['accel_limits']))
        return actions.astype(np.float32), dict(accel_ratio=ratio, updates=self.updates)

    def sample(self):
        with self.lock:
            return self.rows.sample(self.args.batch)

    def train_block(self):
        if len(self.rows) < self.args.min_rows:
            return None
        start, losses = time.perf_counter(), []
        for _ in range(self.args.updates):
            batch = (self.next_batch or self.pool.submit(self.sample)).result()
            self.next_batch = self.pool.submit(self.sample)
            losses.append(self.step(batch))
        return dict(loss=float(np.mean(losses)), updates=self.updates, rows=len(self.rows),
                    samples_per_s=self.args.updates * self.args.batch / (time.perf_counter() - start))

    def step(self, batch):
        m, n0 = self.args.micro, self.args.gpu0_micros
        n = self.args.batch // m
        self.key, *keys = jax.random.split(self.key, n + 1)

        def run(params, device, micros, gated):
            put = lambda i: jax.device_put({k: v[i * m:(i + 1) * m] for k, v in batch.items()}, device)
            total, loss, shard = None, 0., put(micros[0])
            for j, i in enumerate(micros):
                if gated:
                    self.gate.wait()
                t0 = time.perf_counter()
                l, g = grad(self.apply, params, shard, jax.device_put(keys[i], device))
                if j + 1 < len(micros):
                    shard = put(micros[j + 1])   # copied while this microbatch computes
                total = g if total is None else add(total, g)
                loss += float(l)
                if gated:
                    self.gate.timed(time.perf_counter() - t0)
            return total, loss

        other = self.pool.submit(lambda: run(jax.device_put(self.params, self.gpu1), self.gpu1, range(n0, n), False))
        total, loss = run(self.params, self.gpu0, range(n0), True)
        g1, l1 = other.result()
        self.gate.wait()
        self.params, self.opt = update(self.params, self.opt, add(total, jax.device_put(g1, self.gpu0)), float(n))
        self.served = jax.block_until_ready(self.params)
        self.updates += 1
        return (loss + l1) / n

    def state(self):
        return serialization.to_state_dict(dict(params=self.params, opt=self.opt, updates=self.updates))

    def restore(self, state):
        s = serialization.from_state_dict(dict(params=self.params, opt=self.opt, updates=0), state)
        self.params, self.opt = jax.device_put((s['params'], s['opt']), self.gpu0)
        self.served, self.updates = self.params, int(s['updates'])


if __name__ == '__main__':
    p = server.parser()
    p.add_argument('--batch', type=int, default=960)
    p.add_argument('--micro', type=int, default=240, help='microbatch rows')
    p.add_argument('--gpu0-micros', type=int, default=2, help='microbatches per step on the inference GPU')
    p.add_argument('--updates', type=int, default=5, help='optimizer steps per block')
    p.add_argument('--candidates', type=int, default=8, help='sampled chunks per request (chunk filter)')
    p.add_argument('--min-rows', type=int, default=1)
    server.main(Algorithm, p)
