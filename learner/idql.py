"""Live imitation + critic: the BC policy of learner/live_imitation_stock.py, unchanged, with a critic that ranks its
samples (policy extraction as in IDQL, Hansen-Estruch et al. 2023, "IDQL: Implicit Q-learning as an actor-critic method
with diffusion policies").

BC is the base method: the same data rule, two-GPU step and inference gate. The critic Q(observation, E commands)
learns from every committed episode, successes and truncations: one transition per executed policy decision, from its
observation to the next decision or the segment end, and one per E human rows of a segment. Its observation is its own
image encoder (trained by the critic loss), the normalized joint positions, the committed command and the delay.
In training the critic's images get DrQ random shifts (Kostrikov et al. 2021), drawn independently for the observation
and the next observation; --no-critic-aug turns them off. Reward 1 at the last row of a success, which does not
bootstrap; truncated episodes bootstrap. The discount exponent is
the elapsed ticks. TD target: K base samples at the next observation from the BC weights at the start of the block,
the best by the min of 2 random target heads, valued by another 2 random heads. The target critic is an EMA.

Training: the first --critic-start BC updates are BC only. After that, GPU1 runs --critic-updates critic updates of
--critic-batch rows per block alongside its BC microbatches (GPU0 takes more of them: --gpu0-micros 3 of 4).
Inference: --candidates base samples, ordered by min-of-2-random-heads Q once the critic has trained (before that, in
sampling order); the first that passes the chunk filter is sent.

  python -m learner.idql --run runs/towel_01
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import time

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import serialization

from episode import action_windows
from learner import policy, server
from learner.data import Rows, normalize
from learner.live_imitation_stock import Algorithm as LiveImitation
from learner.networks import Critic, Encoder, random_shift
from safety import constrain, pick

GAMMA, TAU, HEADS = .99, .005, 10
TX = optax.adam(3e-4)


def context(qpos, committed, delay, norm):
    """(B, 2D + 1) critic state: normalized joint positions, normalized committed command (0 if none), delay."""
    committed = normalize(committed, norm['action']) * (delay > 0)[:, None]
    return np.concatenate([normalize(qpos, norm['qpos']), committed, delay[:, None]], 1).astype(np.float32)


def critic_rows(ep, norm, E, rate):
    """One transition per E human rows of a segment and per executed policy decision (to the next decision in its
    segment, else the segment end). The observation after a window is the decision made at its end row (a hand-back's
    first request), else that row's, else the episode's final one."""
    n, end, d = len(ep['qpos']), ep['segment_end'], ep['decisions']
    seg = ep['segment']
    first = np.maximum.accumulate(np.where(np.r_[True, seg[1:] != seg[:-1]], np.arange(n), 0))
    starts = np.flatnonzero(ep['human'] & ((np.arange(n) - first) % E == 0))
    row = lambda i: (ep['image'][i], ep['qpos'][i], ep['qpos'][i], 0)
    decision = lambda k: (d['image'][k], d['qpos'][k], d['committed'][k], d['delay'][k])
    obs = [row(i) for i in starts]
    windows = list(zip(starts, np.minimum(starts + E, end[starts]), action_windows(ep, starts, E)[0]))
    rows = d['row'] if d else []
    for k, i in enumerate(rows):
        j = rows[k + 1] if k + 1 < len(rows) and rows[k + 1] < end[i] else end[i]
        # a priming request and the first prefetch can share a row: the priming one then spans no ticks
        if j > i:
            obs.append(decision(k))
            windows.append((i, j, d['actions'][k]))
    at = {rows[k]: decision(k) for k in reversed(range(len(rows)))}
    final = (ep['final_image'], ep['final_qpos'], ep['final_qpos'], 0)
    after = [at[j] if j in at else row(j) if j < n else final for _, j, _ in windows]
    field = lambda items, x: np.asarray([v[x] for v in items])
    state = lambda items: context(field(items, 1), field(items, 2), field(items, 3).astype(np.float32), norm)
    i, j = field(windows, 0), field(windows, 1)
    terminal = (j == n) & (ep['attrs']['outcome'] == 'success')
    elapsed = (ep['time'][j - 1] - ep['time'][i]) * rate + 1
    return dict(images=field(obs, 0), state=state(obs),
                actions=normalize(field(windows, 2), norm['action']).reshape(len(i), -1),
                reward=(terminal * GAMMA ** (elapsed - 1)).astype(np.float32),
                discount=(GAMMA ** elapsed).astype(np.float32), mask=(~terminal).astype(np.float32),
                next_images=field(after, 0), next_state=state(after))


def critic_obs(encoder, images, state):
    return jnp.concatenate([Encoder().apply({'params': encoder}, images.astype(jnp.float32) / 255.), state], -1)


def min2(key, target, obs, actions):
    """min over 2 random heads of the target critic."""
    idx = jax.random.choice(key, HEADS, (2,), replace=False)
    return Critic(2).apply({'params': jax.tree_util.tree_map(lambda p: p[idx], target)}, obs, actions).min(0)


@jax.jit
def score(encoder, target, images, state, chunks, key, am, ast):
    K = chunks.shape[0]
    obs = jnp.repeat(critic_obs(encoder, images[None], state[None]), K, 0)
    return min2(key, target, obs, ((chunks - am) / ast).reshape(K, -1))


def base_samples(apply, params, images, state, key, consts, K, H, E):
    """(B, K, E * D) normalized base chunks for critic states, as policy.candidates makes them."""
    encode, denoise = apply
    am, ast, qm, qs = consts['norm']
    B, D = state.shape[0], am.shape[0]
    z = encode({'params': params['encoder']}, images.astype(jnp.float32) / 255.)
    raw = policy.ddim(denoise, params['denoiser'], jnp.repeat(jnp.concatenate([z, state[:, :D]], -1), K, 0), key,
                      (B * K, H, D)) * ast + am
    delay = jnp.repeat(state[:, 2 * D].astype(jnp.int32), K)
    chunk = jnp.take_along_axis(raw, (delay[:, None] + jnp.arange(E))[:, :, None], 1)
    anchor = jnp.where(state[:, 2 * D:] > 0, state[:, D:2 * D] * ast + am, state[:, :D] * qs + qm)
    # the actor's default smoothing (c1 needs the command velocity, which critic states do not keep)
    chunk = policy.limit(chunk, jnp.repeat(anchor, K, 0), consts['lo'], consts['hi'], consts['step'], 'poly2')
    return ((chunk - am) / ast).reshape(B, K, E * D)


@partial(jax.jit, static_argnames=('apply', 'K', 'H', 'E', 'aug'))
def critic_step(apply, base, critic, opt, target, batch, key, consts, *, K, H, E, aug):
    ks, k1, k2 = jax.random.split(key, 3)
    B = batch['reward'].shape[0]
    images, next_images = batch['images'], batch['next_images']
    if aug:   # DrQ: the critic sees independently shifted observation and next observation; the base policy does not
        ka, kb = jax.random.split(jax.random.fold_in(key, 1))
        images, next_images = random_shift(ka, images), random_shift(kb, next_images)
    nxt = jax.lax.stop_gradient(critic_obs(critic['encoder'], next_images, batch['next_state']))
    cand = base_samples(apply, base, batch['next_images'], batch['next_state'], ks, consts, K, H, E)
    q = min2(k1, target, jnp.repeat(nxt, K, 0), cand.reshape(B * K, -1)).reshape(B, K)
    y = batch['reward'] + batch['discount'] * batch['mask'] * min2(k2, target, nxt, cand[jnp.arange(B), q.argmax(1)])

    def loss(p):
        q = Critic(HEADS).apply({'params': p['critic']}, critic_obs(p['encoder'], images, batch['state']),
                                batch['actions'])
        return jnp.mean((q - y) ** 2), q.mean()
    (value, q), grads = jax.value_and_grad(loss, has_aux=True)(critic)
    updates, opt = TX.update(grads, opt, critic)
    critic = optax.apply_updates(critic, updates)
    return critic, opt, optax.incremental_update(critic['critic'], target, TAU), dict(critic_loss=value, q=q, target=y.mean())


class Algorithm(LiveImitation):
    def __init__(self, spec, norm, args):
        D, E = spec['dim'], spec['execute']
        ke, kq = jax.random.split(jax.random.PRNGKey(args.seed + 3))
        self.critic = dict(encoder=Encoder().init(ke, jnp.zeros((1,) + tuple(spec['image_shape'])))['params'],
                           critic=Critic(HEADS).init(kq, jnp.zeros((1, 512 + 2 * D + 1)), jnp.zeros((1, E * D)))['params'])
        self.critic_opt, self.target = TX.init(self.critic), self.critic['critic']
        # inference (compiled by the base __init__) reads this copy on the default device, GPU0
        self.served_critic = (self.critic['encoder'], self.target)
        self.critic_updates = 0
        super().__init__(spec, norm, args)
        self.critic, self.critic_opt, self.target = jax.device_put((self.critic, self.critic_opt, self.target), self.gpu1)
        self.critic_key = jax.device_put(jax.random.PRNGKey(args.seed + 4), self.gpu1)
        self.critic_consts = jax.device_put(self.consts, self.gpu1)
        self.critic_table = Rows(args.seed + 1)
        self.critic_pool = ThreadPoolExecutor(1)
        (h, w, c), B = spec['image_shape'], args.critic_batch
        zeros = dict(images=np.zeros((B, h, w, c), np.uint8), state=np.zeros((B, 2 * D + 1), np.float32),
                     actions=np.zeros((B, E * D), np.float32), reward=np.zeros(B, np.float32),
                     discount=np.ones(B, np.float32), mask=np.ones(B, np.float32))
        zeros.update(next_images=zeros['images'], next_state=zeros['state'])
        jax.block_until_ready(critic_step(self.apply, jax.device_put(self.params, self.gpu1), self.critic, self.critic_opt,
                                          self.target, jax.device_put(zeros, self.gpu1), self.critic_key,
                                          self.critic_consts, K=args.candidates, H=self.H, E=self.E, aug=args.critic_aug))
        # the request path scores only once the critic trains: compile it now, not on the robot's first request then
        jax.block_until_ready(score(*self.served_critic, zeros['images'][0], zeros['state'][0],
                                    np.zeros((args.candidates, E, D)), jax.random.PRNGKey(0), *self.consts['norm'][:2]))

    def add(self, name, ep):
        super().add(name, ep)
        rows = critic_rows(ep, self.norm, self.E, self.spec['rate'])
        with self.lock:
            self.critic_table.add(rows)

    def infer(self, h, arrays):
        received = time.monotonic()
        state = context(arrays['qpos'][None], arrays['anchor'][None], np.array([h['delay']], np.float32), self.norm)[0]
        bounds, step = np.asarray(self.spec['bounds']), np.asarray(self.spec['step'])
        with self.gate.inference():
            c = self.consts
            self.infer_key, key, qkey = jax.random.split(self.infer_key, 3)
            out = policy.candidates(self.apply, self.served, arrays['images'], arrays['qpos'], arrays['anchor'],
                                    h['delay'], key, c['norm'], None, None, None, K=self.args.candidates, H=self.H, E=self.E)
            out = policy.smooth(np.asarray(out, np.float64), arrays['anchor'], arrays['velocity'], h['smoothing'],
                                self.spec['rate'])
            # the critic scores the commands the robot would execute
            out = np.stack([constrain(x, arrays['start'], bounds, step) for x in out])
            q = np.asarray(score(*self.served_critic, arrays['images'], state, out, qkey, *c['norm'][:2])) \
                if self.critic_updates else np.zeros(len(out))
        self.gate.expect(received, h['delay'], self.E, self.spec['rate'])
        order = np.argsort(-q, kind='stable')   # before the critic trains: sampling order
        actions, ratio = pick(out[order], arrays['start'], arrays['velocity'], bounds, step, self.spec['rate'],
                              np.asarray(self.spec['accel_limits']))
        rank = int(np.flatnonzero((out[order] == actions).all((1, 2)))[0])
        return actions.astype(np.float32), dict(accel_ratio=ratio, updates=self.updates, critic_updates=self.critic_updates,
                                                q=float(q[order[rank]]), rank=rank)

    def update_critic(self, base, batch):
        self.critic_key, key = jax.random.split(self.critic_key)
        self.critic, self.critic_opt, self.target, info = critic_step(
            self.apply, base, self.critic, self.critic_opt, self.target, jax.device_put(batch, self.gpu1), key,
            self.critic_consts, K=self.args.candidates, H=self.H, E=self.E, aug=self.args.critic_aug)
        return info

    def critic_block(self, base):
        start, infos = time.perf_counter(), []
        for _ in range(self.args.critic_updates):
            with self.lock:
                batch = self.critic_table.sample(self.args.critic_batch)
            # waiting for each update keeps at most one queued on GPU1, so the BC microbatches there interleave
            infos.append(jax.device_get(self.update_critic(base, batch)))
        self.gate.wait()   # the copy onto GPU0 must not delay a robot request either
        self.served_critic = jax.block_until_ready(jax.device_put((self.critic['encoder'], self.target), self.gpu0))
        self.critic_updates += self.args.critic_updates
        return dict({k: float(np.mean([x[k] for x in infos])) for k in infos[0]}, critic_rows=len(self.critic_table),
                    critic_updates=self.critic_updates,
                    critic_updates_per_s=self.args.critic_updates / (time.perf_counter() - start))

    def train_block(self):
        if self.updates < self.args.critic_start or len(self.rows) < self.args.min_rows:
            return super().train_block()
        critic = self.critic_pool.submit(self.critic_block, jax.device_put(self.params, self.gpu1))
        return dict(super().train_block(), **critic.result())

    def state(self):
        return dict(super().state(), critic=serialization.to_state_dict(dict(
            params=self.critic, opt=self.critic_opt, target=self.target, updates=self.critic_updates)))

    def restore(self, state):
        super().restore(state)
        s = serialization.from_state_dict(dict(params=self.critic, opt=self.critic_opt, target=self.target, updates=0),
                                          state['critic'])
        self.critic, self.critic_opt, self.target = jax.device_put((s['params'], s['opt'], s['target']), self.gpu1)
        self.served_critic = jax.device_put((self.critic['encoder'], self.target), self.gpu0)
        self.critic_updates = int(s['updates'])


if __name__ == '__main__':
    p = server.parser()
    p.add_argument('--batch', type=int, default=960)
    p.add_argument('--micro', type=int, default=240, help='microbatch rows')
    p.add_argument('--gpu0-micros', type=int, default=3, help='BC microbatches per step on the inference GPU')
    p.add_argument('--updates', type=int, default=5, help='BC optimizer steps per block')
    p.add_argument('--candidates', type=int, default=16, help='base samples the critic ranks (requests and TD targets)')
    p.add_argument('--min-rows', type=int, default=1)
    p.add_argument('--critic-start', type=int, default=1500, help='BC updates before the critic trains')
    p.add_argument('--critic-updates', type=int, default=20, help='critic updates per block')
    p.add_argument('--critic-batch', type=int, default=64)
    p.add_argument('--critic-aug', action=argparse.BooleanOptionalAction, default=True,
                   help='DrQ random shifts (4 px) of the critic images in training (--no-critic-aug turns them off)')
    server.main(Algorithm, p)
