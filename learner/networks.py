from typing import Sequence

import flax.linen as nn
import jax
import jax.numpy as jnp

init = nn.initializers.xavier_uniform


def random_shift(key, images, pad=4):
    """DrQ image augmentation (Kostrikov et al. 2021): pad (B, H, W, C) images by repeating their edges, then crop back
    to H x W at an independent random offset per sample, the same for every camera of that sample."""
    B, h, w, c = images.shape
    x = jnp.pad(images, ((0, 0), (pad, pad), (pad, pad), (0, 0)), mode='edge')
    off = jax.random.randint(key, (B, 2), 0, 2 * pad + 1)
    return jax.vmap(lambda im, o: jax.lax.dynamic_slice(im, (o[0], o[1], 0), (h, w, c)))(x, off)


def normalize_images(x):
    """(..., H, W, 3 * cameras) in [0, 1] -> ImageNet-normalized."""
    n = x.shape[-1] // 3
    return (x - jnp.array([.485, .456, .406] * n)) / jnp.array([.229, .224, .225] * n)


class ResNetBlock(nn.Module):
    ch: int
    stride: int = 1

    @nn.compact
    def __call__(self, x):
        y = nn.relu(nn.GroupNorm(4)(x))
        y = nn.Conv(self.ch, (3, 3), (self.stride, self.stride), padding='SAME', use_bias=False)(y)
        y = nn.relu(nn.GroupNorm(4)(y))
        y = nn.Conv(self.ch, (3, 3), padding='SAME', use_bias=False)(y)
        if x.shape[-1] != self.ch or self.stride != 1:
            x = nn.Conv(self.ch, (1, 1), (self.stride, self.stride), use_bias=False)(x)
        return x + y


class Encoder(nn.Module):
    """Pre-activation ResNet-34 with GroupNorm over the channel-stacked cameras (in [0, 1]) -> 512-d latent."""
    stages: Sequence[int] = (3, 4, 6, 3)
    latent: int = 512

    @nn.compact
    def __call__(self, x):
        x = nn.Conv(64, (7, 7), (2, 2), padding='SAME', use_bias=False)(normalize_images(x))
        x = nn.max_pool(x, (3, 3), (2, 2), padding='SAME')
        for i, n in enumerate(self.stages):
            for b in range(n):
                x = ResNetBlock(64 * 2 ** i, 2 if b == 0 and i > 0 else 1)(x)
        x = nn.relu(nn.GroupNorm(4)(x)).reshape(x.shape[0], -1)
        return nn.tanh(nn.LayerNorm()(nn.Dense(self.latent)(x)))


class Denoiser(nn.Module):
    """eps(obs, noisy flattened chunk, t): learnable Fourier time features -> MLP, then a 3-block MLP ResNet."""
    out: int
    hidden: int = 512
    blocks: int = 3

    @nn.compact
    def __call__(self, obs, x, t):
        w = self.param('fourier', nn.initializers.normal(.2), (64, 1))
        f = 2 * jnp.pi * t @ w.T
        cond = nn.Dense(256, kernel_init=init())(jnp.concatenate([jnp.cos(f), jnp.sin(f)], -1))
        cond = nn.Dense(256, kernel_init=init())(nn.swish(cond))
        h = nn.Dense(self.hidden, kernel_init=init())(jnp.concatenate([x, obs, cond], -1))
        for _ in range(self.blocks):
            y = nn.Dense(self.hidden * 4)(nn.LayerNorm()(h))
            h = h + nn.Dense(self.hidden)(nn.swish(y))
        return nn.Dense(self.out, kernel_init=init())(nn.swish(h))


class MLP(nn.Module):
    hidden: Sequence[int] = (256, 256, 256)
    out: int = 1

    @nn.compact
    def __call__(self, x):
        for h in self.hidden:
            x = nn.relu(nn.LayerNorm()(nn.Dense(h, kernel_init=init())(x)))
        return nn.Dense(self.out, kernel_init=init())(x)


class Critic(nn.Module):
    """`heads` independent Q(obs, action) MLPs; returns (heads, batch)."""
    heads: int = 10

    @nn.compact
    def __call__(self, obs, action):
        q = nn.vmap(MLP, variable_axes={'params': 0}, split_rngs={'params': True}, in_axes=None, out_axes=0,
                    axis_size=self.heads)()
        return q(jnp.concatenate([obs, action], -1))[..., 0]
