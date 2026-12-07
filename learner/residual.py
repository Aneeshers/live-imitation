"""Live imitation, then a per-tick TD3 residual (Fujimoto et al. 2018) on the frozen base policy, learned on the robot.

Phase 1 is learner/live_imitation_stock.py, unchanged. The operator presses X twice on the actor (op 'freeze'): at the
next block boundary BC stops for good, and every episode committed so far is the offline data. The robot runs the frozen
base for --warmup more committed episodes; then the residual trains on GPU1 and the robot executes base + delta at every
tick. GPU0 serves the base chunks and the residuals.

Residual. The command at tick t+1 is b + edit * tanh(mu), b the base command queued for that tick, edit = 0.1 action
std per joint, at most 0.05 rad, 0 on the jaws. mu sees the critic's encoding (no gradient) of the wrist cameras at tick
t, the normalized joint positions and command of tick t, the phase of tick t+1 in its chunk, and b: like every chunk
request it is computed one tick early. Its last layer starts at zero, so the residual starts at exactly 0; a hinge
0.01 relu(|pre-tanh| - 1.5)^2 keeps it out of saturation. The first command of a chunk gets its residual in the chunk
reply, the others from 'residual' requests.

Critic rows, one per recorded tick i whose next two ticks are in its segment, or whose next tick ends a success:
observation i, command i+1, reward and mask of row i+1, observation i+1 with the base and phase of tick i+2. Policy
rows have their recorded base; human rows (human starts, takeovers, replays) get theirs from the frozen base, one
delay-1 chunk per E rows. Reward 1 and mask 0 at the last row of a success; the discount is gamma per elapsed tick.

TD3: 10 LayerNorm critic heads on a fresh image encoder trained by the critic loss only, its training images given
DrQ random shifts (Kostrikov et al. 2021; --no-critic-aug turns them off); target = min of 2 random
target heads at b' + edit * clip(mu' + clip(N(0, .2), -.5, .5), -1, 1), gamma .99, tau .005, no target actor.
Blocks of 20 critic updates of 64 rows drawn uniformly from one buffer (offline + online), an actor update after every
2; at most --utd critic updates per online row. Exploration noise .2 (--explore 0 for evaluation). Grad-norm clip 10.

  python -m learner.residual --run runs/needle_01
"""
import argparse
from functools import partial
import time

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import serialization

from learner import policy, server
from learner.data import Rows, normalize
from learner.idql import HEADS, critic_obs, min2
from learner.live_imitation_stock import Algorithm as LiveImitation
from learner.networks import Critic, Encoder, init, random_shift
from safety import constrain, per_arm

GAMMA, TAU = .99, .005
TX = optax.chain(optax.clip_by_global_norm(10.), optax.adam(3e-4))


class Actor(nn.Module):
    """Pre-tanh residual (normalized units / edit)."""
    out: int

    @nn.compact
    def __call__(self, x):
        for _ in range(3):
            x = nn.relu(nn.Dense(256, kernel_init=init())(x))
        return nn.Dense(self.out, kernel_init=nn.initializers.zeros)(x)


def mu(actor, obs, base):
    return Actor(base.shape[-1]).apply({'params': actor}, jnp.concatenate([obs, base], -1))


@jax.jit
def residual_mean(encoder, actor, images, state, base):
    return jnp.tanh(mu(actor, critic_obs(encoder, images[None], state[None]), base[None]))[0]


@partial(jax.jit, static_argnames=('apply', 'H', 'E'))
def base_chunks(apply, params, images, qpos, anchor, key, consts, *, H, E):
    """One delay-1 chunk (B, E, D) per observation, as policy.candidates makes them (no chunk filter)."""
    sample = lambda i, q, a, k: policy.candidates(apply, params, i, q, a, 1, k, consts['norm'], consts['lo'], consts['hi'],
                                                  consts['step'], K=1, H=H, E=E)[0]
    return jax.vmap(sample)(images, qpos, anchor, jax.random.split(key, len(qpos)))


@partial(jax.jit, static_argnames=('aug',))
def td3_block(nets, opt, target, batch, key, edit, aug):
    """len(batch) critic updates, an actor update after every 2 (on the second minibatch). With aug, every image the
    critic, its target and the actor read in training gets an independent DrQ random shift."""
    def critic_update(carry, b):
        nets, opt, target, key = carry
        key, kn, kh = jax.random.split(key, 3)
        if aug:
            key, ki, kj = jax.random.split(key, 3)
            b = dict(b, images=random_shift(ki, b['images']), next_images=random_shift(kj, b['next_images']))
        nxt = jax.lax.stop_gradient(critic_obs(nets['encoder'], b['next_images'], b['next_state']))
        m = jnp.tanh(mu(nets['actor'], nxt, b['next_base']))
        noise = jnp.clip(.2 * jax.random.normal(kn, m.shape), -.5, .5)
        nxt_action = b['next_base'] + edit * jnp.clip(m + noise, -1, 1)
        y = b['reward'] + b['discount'] * b['mask'] * min2(kh, target, nxt, nxt_action)

        def loss(p):
            q = Critic(HEADS).apply({'params': p['critic']}, critic_obs(p['encoder'], b['images'], b['state']), b['action'])
            return jnp.mean((q - y) ** 2), q.mean()
        p = dict(encoder=nets['encoder'], critic=nets['critic'])
        (value, q), grads = jax.value_and_grad(loss, has_aux=True)(p)
        updates, opt_c = TX.update(grads, opt['critic'], p)
        p = optax.apply_updates(p, updates)
        target = optax.incremental_update(p['critic'], target, TAU)
        return (dict(nets, **p), dict(opt, critic=opt_c), target, key), dict(critic_loss=value, q=q, target_q=y.mean())

    def actor_update(nets, opt, b):
        obs = jax.lax.stop_gradient(critic_obs(nets['encoder'], b['images'], b['state']))

        def loss(a):
            pre = mu(a, obs, b['base'])
            q = Critic(HEADS).apply({'params': nets['critic']}, obs, b['base'] + edit * jnp.tanh(pre)).mean()
            return -q + .01 * jnp.mean(jax.nn.relu(jnp.abs(pre) - 1.5) ** 2), (q, jnp.abs(jnp.tanh(pre)))
        (_, (q, m)), grads = jax.value_and_grad(loss, has_aux=True)(nets['actor'])
        updates, opt_a = TX.update(grads, opt['actor'], nets['actor'])
        return dict(nets, actor=optax.apply_updates(nets['actor'], updates)), dict(opt, actor=opt_a), dict(
            actor_q=q, mu_abs=m.mean(), mu_saturated=(m > .9).mean())

    def group(carry, bg):
        carry, ci = jax.lax.scan(critic_update, carry, bg)
        nets, opt, target, key = carry
        b = jax.tree_util.tree_map(lambda x: x[-1], bg)
        if aug:
            key, ka = jax.random.split(key)
            b = dict(b, images=random_shift(ka, b['images']))
        nets, opt, ai = actor_update(nets, opt, b)
        return (nets, opt, target, key), dict(ai, **{k: v.mean() for k, v in ci.items()})
    grouped = jax.tree_util.tree_map(lambda x: x.reshape((-1, 2) + x.shape[1:]), batch)
    (nets, opt, target, _), info = jax.lax.scan(group, (nets, opt, target, key), grouped)
    return nets, opt, target, {k: v.mean() for k, v in info.items()}


class Algorithm(LiveImitation):
    def __init__(self, spec, norm, args):
        self.active = False   # the base __init__ compiles inference through self.infer
        super().__init__(spec, norm, args)
        D, (h, w, _), E = spec['dim'], spec['image_shape'], self.E
        wrist = [i for i, c in enumerate(spec['cameras']) if c.startswith('wrist')]
        self.cams = np.concatenate([np.arange(3 * i, 3 * i + 3) for i in wrist])
        std = np.asarray(norm['action']['std'], np.float32)
        self.edit = (np.minimum(.1, .05 / std) * per_arm(1, 0, D)).astype(np.float32)
        self.edit_rad = self.edit * std
        ke, kq, ka = jax.random.split(jax.random.PRNGKey(args.seed + 5), 3)
        S = 512 + 2 * D + E
        nets = dict(encoder=Encoder().init(ke, jnp.zeros((1, h, w, len(self.cams))))['params'],
                    critic=Critic(HEADS).init(kq, jnp.zeros((1, S)), jnp.zeros((1, D)))['params'],
                    actor=Actor(D).init(ka, jnp.zeros((1, S + D)))['params'])
        opt = dict(critic=TX.init(dict(encoder=nets['encoder'], critic=nets['critic'])), actor=TX.init(nets['actor']))
        self.nets, self.td3_opt, self.target = jax.device_put((nets, opt, nets['critic']), self.gpu1)
        self.served_residual = jax.device_put((nets['encoder'], nets['actor']), self.gpu0)
        self.td3_key = jax.device_put(jax.random.PRNGKey(args.seed + 6), self.gpu1)
        self.noise = np.random.default_rng(args.seed + 7)
        self.offline, self.freeze_at, self.frozen = -1, None, None
        self.count, self.waiting = 0, []
        self.frames, self.table = Rows(args.seed + 8), Rows(args.seed + 9)
        self.online_rows = self.critic_updates = self.actor_updates = 0
        self.next_rows = None
        U, B = args.critic_updates, args.critic_batch
        zeros = dict(images=np.zeros((U, B, h, w, len(self.cams)), np.uint8), state=np.zeros((U, B, S - 512), np.float32),
                     action=np.zeros((U, B, D), np.float32), base=np.zeros((U, B, D), np.float32),
                     reward=np.zeros((U, B), np.float32), mask=np.ones((U, B), np.float32),
                     discount=np.ones((U, B), np.float32))
        zeros.update(next_images=zeros['images'], next_state=zeros['state'], next_base=zeros['base'])
        jax.block_until_ready(td3_block(self.nets, self.td3_opt, self.target, jax.device_put(zeros, self.gpu1), self.td3_key,
                                        self.edit, aug=args.critic_aug))
        self.delta(np.zeros((h, w, 3 * len(spec['cameras'])), np.uint8), np.zeros(D, np.float32), np.zeros(D, np.float32),
                   np.zeros(D, np.float32), 0)
        self.frozen_consts = jax.device_put(self.consts, self.gpu1)
        q = np.zeros((64, D), np.float32)
        jax.block_until_ready(base_chunks(self.apply, jax.device_put(self.params, self.gpu1),
                                          np.zeros((64,) + tuple(spec['image_shape']), np.uint8), q, q, self.td3_key,
                                          self.frozen_consts, H=self.H, E=self.E))

    def add(self, name, ep):
        if self.offline < 0:
            super().add(name, ep)
        with self.lock:
            self.waiting.append((self.count, ep))
            self.count += 1

    def freeze(self, h, arrays):
        with self.lock:
            if self.freeze_at is None:
                self.freeze_at = self.count
        return dict(frozen_after=self.freeze_at), None

    def delta(self, images, qpos, committed, base, phase):
        """Physical delta (D,) for one tick."""
        n = self.norm
        state = np.concatenate([normalize(qpos, n['qpos']), normalize(committed, n['action']), np.eye(self.E)[phase]])
        m = np.asarray(residual_mean(*self.served_residual, images[..., self.cams], state.astype(np.float32),
                                     normalize(base, n['action'])))
        d = np.clip(m + self.args.explore * self.noise.standard_normal(m.shape), -1, 1)
        return (d * self.edit_rad).astype(np.float32)

    def infer(self, h, arrays):
        actions, reply = super().infer(h, arrays)
        if self.active and h['delay'] == 1:
            # the chunk's first command as the actor will queue it
            base = constrain(actions[:1].astype(float), arrays['start'], np.asarray(self.spec['bounds']),
                             np.asarray(self.spec['step']))[0]
            reply['delta'] = self.delta(arrays['images'], arrays['qpos'], arrays['committed'], base, 0).tolist()
        return actions, dict(reply, residual=self.active)

    def residual(self, h, arrays):
        return dict(tick=h['tick']), dict(delta=self.delta(arrays['images'], arrays['qpos'], arrays['committed'],
                                                           arrays['base'], h['phase']))

    def critic_rows(self, ep):
        n, E, seg, plan = len(ep['qpos']), self.E, ep['segment'], ep['plan']
        idx = np.arange(n)
        start = np.r_[True, (plan[1:] != plan[:-1]) | (seg[1:] != seg[:-1])]
        offset = idx - np.maximum.accumulate(np.where(start, idx, 0))
        # policy rows recorded with no residual have no base: it is the command
        base = np.where(~ep['human'][:, None] & np.isnan(ep['base']), ep['action'], ep['base'])
        # a human run's row s, s + E, ...: one base chunk, the bases of the next E rows
        slot = (offset - 1) % E
        human = ep['human'] & (offset > 0)
        points = np.unique((idx - 1 - slot)[human])
        if len(points):
            chunks = np.concatenate([self.sample_bases(ep, points[k:k + 64]) for k in range(0, len(points), 64)])
            base[human] = chunks[np.searchsorted(points, (idx - 1 - slot)[human]), slot[human]]
        # a late chunk's hold rows repeat the plan: they count as its last tick
        phase = np.eye(E, dtype=np.float32)[np.where(ep['human'], slot, np.minimum(offset, E - 1))]
        has = np.isfinite(base).all(1)
        i = idx[:-1]
        a, b = i + 1, np.minimum(i + 2, n - 1)
        end = (a == n - 1) & (ep['attrs']['outcome'] == 'success')
        keep = (seg[i] == seg[a]) & has[a] & (end | ((a < n - 1) & (seg[b] == seg[a]) & has[b]))
        i, a, b, end = i[keep], a[keep], b[keep], end[keep]
        ticks = np.diff(ep['time'], append=np.inf) * self.spec['rate']
        state = np.concatenate([normalize(ep['qpos'], self.norm['qpos']), normalize(ep['action'], self.norm['action']),
                                np.roll(phase, -1, 0)], 1)
        rows = dict(obs=i, next=a, state=state[i], next_state=state[a],
                    action=normalize(ep['action'][a], self.norm['action']),
                    base=normalize(base[a], self.norm['action']), next_base=normalize(base[b], self.norm['action']),
                    reward=end.astype(np.float32), mask=(~end).astype(np.float32),
                    discount=(GAMMA ** np.where(ep['complete'][a], 1, np.clip(ticks[a], .5, 10))).astype(np.float32))
        return ep['image'][..., self.cams], rows

    def sample_bases(self, ep, points):
        k = len(points)
        pad = lambda x: np.concatenate([x[points], np.repeat(x[points[-1:]], 64 - k, 0)])
        self.td3_key, key = jax.random.split(self.td3_key)
        out = base_chunks(self.apply, self.frozen, pad(ep['image']), pad(ep['qpos']).astype(np.float32),
                          pad(ep['action']).astype(np.float32), key, self.frozen_consts, H=self.H, E=self.E)
        return np.asarray(out, np.float64)[:k]

    def collect(self):
        with self.lock:
            waiting, self.waiting = self.waiting, []
        for number, ep in waiting:
            frames, rows = self.critic_rows(ep)
            with self.lock:
                rows.update(obs=rows['obs'] + len(self.frames), next=rows['next'] + len(self.frames))
                self.frames.add(dict(frame=frames))
                self.table.add(rows)
            if number >= self.offline:
                self.online_rows += len(rows['obs'])

    def sample_critic(self):
        U, B = self.args.critic_updates, self.args.critic_batch
        with self.lock:
            idx = self.table.rng.integers(0, len(self.table), (U, B))
            batch = {k: v[idx] for k, v in self.table.data.items()}
            frames = self.frames.data['frame']
            batch.update(images=frames[batch.pop('obs')], next_images=frames[batch.pop('next')])
        return batch

    def train_block(self):
        if self.offline < 0:
            if self.freeze_at is None:
                return super().train_block()
            self.offline = self.freeze_at
            print('base frozen after %d BC updates; offline data: %d episodes; residual after %d more' % (
                self.updates, self.offline, self.args.warmup), flush=True)
        if self.frozen is None:
            self.frozen = jax.device_put(self.params, self.gpu1)
        self.collect()
        U = self.args.critic_updates
        if self.count - self.offline < self.args.warmup:
            return None
        if not self.active:
            print('residual on: %d rows (%d online); edit (rad) %s' % (
                len(self.table), self.online_rows, np.round(self.edit_rad, 4).tolist()), flush=True)
            self.active = True
        if self.critic_updates + U > self.args.utd * self.online_rows:
            return None
        start = time.perf_counter()
        batch = (self.next_rows or self.pool.submit(self.sample_critic)).result()
        self.next_rows = self.pool.submit(self.sample_critic)
        self.td3_key, key = jax.random.split(self.td3_key)
        self.nets, self.td3_opt, self.target, info = td3_block(self.nets, self.td3_opt, self.target,
                                                               jax.device_put(batch, self.gpu1), key, self.edit,
                                                               aug=self.args.critic_aug)
        info = {k: float(v) for k, v in jax.device_get(info).items()}
        self.served_residual = jax.device_put((self.nets['encoder'], self.nets['actor']), self.gpu0)
        self.critic_updates += U
        self.actor_updates += U // 2
        return dict(info, critic_updates=self.critic_updates, actor_updates=self.actor_updates, rows=len(self.table),
                    online_rows=self.online_rows, utd=self.critic_updates / self.online_rows,
                    critic_updates_per_s=U / (time.perf_counter() - start))

    def state(self):
        return dict(super().state(), residual=serialization.to_state_dict(dict(
            nets=self.nets, opt=self.td3_opt, target=self.target, offline=self.offline,
            critic_updates=self.critic_updates, actor_updates=self.actor_updates)))

    def restore(self, state):
        super().restore(state)
        s = serialization.from_state_dict(dict(nets=self.nets, opt=self.td3_opt, target=self.target, offline=0,
                                               critic_updates=0, actor_updates=0), state['residual'])
        self.nets, self.td3_opt, self.target = jax.device_put((s['nets'], s['opt'], s['target']), self.gpu1)
        self.served_residual = jax.device_put((self.nets['encoder'], self.nets['actor']), self.gpu0)
        self.offline, self.critic_updates = int(s['offline']), int(s['critic_updates'])
        self.actor_updates = int(s['actor_updates'])
        self.freeze_at = None if self.offline < 0 else self.offline


if __name__ == '__main__':
    p = server.parser()
    p.add_argument('--batch', type=int, default=960)
    p.add_argument('--micro', type=int, default=240, help='microbatch rows')
    p.add_argument('--gpu0-micros', type=int, default=2, help='BC microbatches per step on the inference GPU')
    p.add_argument('--updates', type=int, default=5, help='BC optimizer steps per block')
    p.add_argument('--candidates', type=int, default=8, help='sampled chunks per request (chunk filter)')
    p.add_argument('--min-rows', type=int, default=1)
    p.add_argument('--warmup', type=int, default=4, help='committed episodes on the frozen base before residual training')
    p.add_argument('--critic-updates', type=int, default=20, help='critic updates per block (an actor update every 2)')
    p.add_argument('--critic-batch', type=int, default=64)
    p.add_argument('--utd', type=float, default=20., help='at most this many critic updates per online row')
    p.add_argument('--explore', type=float, default=.2, help='exploration noise of the residual (tanh units)')
    p.add_argument('--critic-aug', action=argparse.BooleanOptionalAction, default=True,
                   help='DrQ random shifts (4 px) of the wrist images in training (--no-critic-aug turns them off)')
    server.main(Algorithm, p)
