"""Diffusion action-chunk policy: BC loss, DDIM sampler, chunk smoothing and command limits.

Observation = image latent + normalized joint positions. Action = H future absolute joint targets, z-scored.
"""
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import optax

from learner.networks import Denoiser, Encoder

T = 10
X0_CLIP = 8.
JITTER = (.2, .2, .2, .02)   # brightness, contrast, saturation, hue


def vp_betas(steps=T):
    t = np.arange(1, steps + 1)
    return 1 - np.exp(-.1 / steps - .5 * (10. - .1) * (2 * t - 1) / steps ** 2)


BETAS = vp_betas()
ALPHA_HATS = np.cumprod(1 - BETAS)


def create(rng, H, D, image_shape, hidden=512):
    encoder, denoiser = Encoder(), Denoiser(H * D, hidden)
    ke, kd = jax.random.split(rng)
    z = encoder.init(ke, jnp.zeros((1,) + tuple(image_shape)))['params']
    d = denoiser.init(kd, jnp.zeros((1, 512 + D)), jnp.zeros((1, H * D)), jnp.zeros((1, 1)))['params']
    return dict(encoder=z, denoiser=d), (encoder.apply, denoiser.apply)


def optimizer():
    return dict(encoder=optax.adam(3e-4), denoiser=optax.adamw(3e-4))


def jitter(x, key, strength=JITTER):
    """Per-sample, per-camera colour jitter of (B, h, w, 3n) images in [0, 1]."""
    b, c, s, h = strength
    n, B = x.shape[-1] // 3, x.shape[0]
    x = x.reshape(x.shape[:-1] + (n, 3))
    gray = jnp.array([.299, .587, .114])
    yiq = jnp.array([[.299, .587, .114], [.596, -.274, -.322], [.211, -.523, .312]])
    kb, kc, ks, kh = jax.random.split(key, 4)
    u = lambda k, a: jax.random.uniform(k, (B, 1, 1, n, 1), minval=1 - a, maxval=1 + a)
    x = jnp.clip(x * u(kb, b), 0, 1)
    mean = (x @ gray).mean(axis=(1, 2), keepdims=True)[..., None]
    x = jnp.clip((x - mean) * u(kc, c) + mean, 0, 1)
    g = (x @ gray)[..., None]
    x = jnp.clip((x - g) * u(ks, s) + g, 0, 1)
    th = 2 * jnp.pi * jax.random.uniform(kh, (B, 1, 1, n), minval=-h, maxval=h)
    y = x @ yiq.T
    y = jnp.stack([y[..., 0], y[..., 1] * jnp.cos(th) - y[..., 2] * jnp.sin(th),
                   y[..., 1] * jnp.sin(th) + y[..., 2] * jnp.cos(th)], -1)
    return jnp.clip(y @ jnp.linalg.inv(yiq).T, 0, 1).reshape(x.shape[:-2] + (3 * n,))


def bc_loss(apply, params, batch, key):
    """epsilon-prediction MSE on noised action chunks, masked by `valid` (padding past a segment end)."""
    encode, denoise = apply
    a = batch['actions']
    B, H, D = a.shape
    kt, kn, kj = jax.random.split(key, 3)
    t = jax.random.randint(kt, (B,), 0, T)
    noise = jax.random.normal(kn, a.shape)
    ah = jnp.asarray(ALPHA_HATS)[t, None, None]
    noisy = jnp.sqrt(ah) * a + jnp.sqrt(1 - ah) * noise
    z = encode({'params': params['encoder']}, jitter(batch['images'].astype(jnp.float32) / 255., kj))
    pred = denoise({'params': params['denoiser']}, jnp.concatenate([z, batch['qpos']], -1), noisy.reshape(B, H * D),
                   t[:, None].astype(jnp.float32)).reshape(B, H, D)
    valid = batch['valid'][:, :, None]
    return jnp.mean(jnp.sum((pred - noise) ** 2 * valid, (1, 2)) / jnp.maximum(valid.sum((1, 2)) * D, 1) * (H * D))


def ddim(denoise, params, obs, key, shape):
    """DDIM with eta = 1 (posterior-variance noise, none at t = 0); x0 estimates are clipped to +-X0_CLIP."""
    ah = jnp.asarray(ALPHA_HATS)
    key, k = jax.random.split(key)
    x = jax.random.normal(k, shape)

    def step(carry, t):
        x, key = carry
        eps = denoise({'params': params}, obs, x.reshape(shape[0], -1), jnp.full((shape[0], 1), t, jnp.float32))
        eps = eps.reshape(shape)
        x0 = jnp.clip((x - jnp.sqrt(1 - ah[t]) * eps) / jnp.sqrt(ah[t]), -X0_CLIP, X0_CLIP)
        eps = (x - jnp.sqrt(ah[t]) * x0) / jnp.sqrt(1 - ah[t])
        prev = ah[jnp.maximum(t - 1, 0)]
        sigma = jnp.sqrt((1 - prev) / (1 - ah[t])) * jnp.sqrt(1 - ah[t] / prev)
        key, k = jax.random.split(key)
        x_prev = jnp.sqrt(prev) * x0 + jnp.sqrt(jnp.maximum(1 - prev - sigma ** 2, 0.)) * eps + sigma * jax.random.normal(k, shape)
        return (jnp.where(t > 0, x_prev, x0), key), None
    (x, key), _ = jax.lax.scan(step, (x, key), jnp.arange(T - 1, -1, -1))
    return x


SMOOTHING = dict(poly3=(1, 2, 3), poly2=(1, 2), c1=(2, 3))   # powers of n the chunk may use beyond the start


def projector(E, powers=SMOOTHING['poly3']):
    """Least-squares projector onto sum_p c_p n^p, n = 1..E."""
    n = np.arange(1, E + 1, dtype=float)[:, None]
    A = np.hstack([n ** p for p in powers])
    return A @ np.linalg.pinv(A)


def smooth(chunks, anchor, velocity, kind, rate):
    """(K, E, D) physical chunks projected onto a polynomial that starts at the anchor (the last command): poly3, poly2
    (smoother), or c1, a cubic that also starts with the current command velocity, so chunks join without a kink."""
    n = np.arange(1, chunks.shape[1] + 1, dtype=float)[:, None]
    start = anchor + (n * velocity / rate if kind == 'c1' else 0.)
    return start + np.einsum('ij,kjd->kid', projector(chunks.shape[1], SMOOTHING[kind]), chunks - start)


def limit(chunk, anchor, lo, hi, step, kind='poly3'):
    """Smooth toward the anchor (the last committed command), then clip to bounds and per-tick steps."""
    P = jnp.asarray(projector(chunk.shape[-2], SMOOTHING[kind]), chunk.dtype)
    chunk = anchor[..., None, :] + jnp.einsum('ij,...jd->...id', P, chunk - anchor[..., None, :])

    def tick(prev, a):
        x = jnp.clip(jnp.clip(jnp.clip(a, lo, hi), prev - step, prev + step), lo, hi)
        return x, x
    _, out = jax.lax.scan(tick, anchor, jnp.moveaxis(chunk, -2, 0))
    return jnp.moveaxis(out, 0, -2)


@partial(jax.jit, static_argnames=('apply', 'K', 'H', 'E'))
def candidates(apply, params, images, qpos, anchor, delay, key, norm, lo, hi, step, *, K, H, E):
    """K physical candidate chunks (K, E, D) for one observation. `delay` ticks of the predicted chunk are already
    committed when it arrives; the executed part starts there. lo = None: the raw chunks (smooth them on the host)."""
    encode, denoise = apply
    am, ast, qm, qs = norm
    D = qpos.shape[-1]
    z = encode({'params': params['encoder']}, images[None].astype(jnp.float32) / 255.)
    obs = jnp.repeat(jnp.concatenate([z, ((qpos - qm) / qs)[None]], -1), K, 0)
    raw = ddim(denoise, params['denoiser'], obs, key, (K, H, D)) * ast + am
    chunk = jax.lax.dynamic_slice_in_dim(raw, delay, E, axis=1)
    return chunk if lo is None else limit(chunk, jnp.broadcast_to(anchor, (K, D)), lo, hi, step)
