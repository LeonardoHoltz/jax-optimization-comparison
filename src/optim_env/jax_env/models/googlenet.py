import flax.linen as nn
import jax.numpy as jnp

# ImageNet channel statistics on the [0, 1] scale.
MEAN = jnp.array([0.485, 0.456, 0.406])
STD = jnp.array([0.229, 0.224, 0.225])


def conv(x, features, kernel, stride=1):
    return nn.relu(nn.Conv(features, (kernel, kernel), strides=stride, padding="SAME")(x))


def max_pool(x):
    return nn.max_pool(x, (3, 3), strides=(2, 2), padding="SAME")


def lrn(x, size=5, alpha=1e-4, beta=0.75, k=1.0):
    """Caffe's cross-channel local response normalization: x / (k + α/n Σ x²)^β over n
    neighbouring channels."""
    sq = jnp.pad(x * x, [(0, 0)] * 3 + [(size // 2, size // 2)])
    window = sum(sq[..., i:i + x.shape[-1]] for i in range(size))
    return x / (k + alpha / size * window) ** beta


class Inception(nn.Module):
    c1: int
    c3r: int
    c3: int
    c5r: int
    c5: int
    pool: int

    @nn.compact
    def __call__(self, x):
        return jnp.concatenate([
            conv(x, self.c1, 1),
            conv(conv(x, self.c3r, 1), self.c3, 3),
            conv(conv(x, self.c5r, 1), self.c5, 5),
            conv(nn.max_pool(x, (3, 3), strides=(1, 1), padding="SAME"), self.pool, 1),
        ], axis=-1)


class AuxHead(nn.Module):
    dout: int

    @nn.compact
    def __call__(self, x, deterministic):
        x = nn.avg_pool(x, (5, 5), strides=(3, 3))  # 14x14 -> 4x4
        x = conv(x, 128, 1).reshape((x.shape[0], -1))
        x = nn.Dropout(0.7, deterministic=deterministic)(nn.relu(nn.Dense(1024)(x)))
        return nn.Dense(self.dout)(x)


class GoogLeNet(nn.Module):
    """GoogLeNet / Inception v1 (Szegedy et al. 2014, Table 1), with LRN and no batch norm,
    as in the paper. Takes uint8 NHWC images (224x224) and normalizes them itself, so the
    loader ships 4x fewer bytes to the GPU.

    In training (deterministic=False, aux_logits=True) it returns (main, aux1, aux2): the
    two auxiliary classifiers after 4a and 4d that the paper adds to the loss with weight
    0.3. Evaluation returns the main logits only. Forward-only trainers never see the aux
    heads, so their configs set aux_logits=false to drop those weights."""

    dout: int = 1000
    aux_logits: bool = True

    @nn.compact
    def __call__(self, x, deterministic: bool = True):
        x = (x.astype(jnp.float32) / 255.0 - MEAN) / STD
        x = lrn(max_pool(conv(x, 64, 7, stride=2)))
        x = max_pool(lrn(conv(conv(x, 64, 1), 192, 3)))
        x = Inception(64, 96, 128, 16, 32, 32)(x)
        x = Inception(128, 128, 192, 32, 96, 64)(x)
        x = max_pool(x)
        x = Inception(192, 96, 208, 16, 48, 64)(x)
        # The heads are built at init even though init runs in eval mode, so training finds their weights.
        heads = self.aux_logits and (not deterministic or self.is_initializing())
        aux1 = AuxHead(self.dout)(x, deterministic) if heads else None
        x = Inception(160, 112, 224, 24, 64, 64)(x)
        x = Inception(128, 128, 256, 24, 64, 64)(x)
        x = Inception(112, 144, 288, 32, 64, 64)(x)
        aux2 = AuxHead(self.dout)(x, deterministic) if heads else None
        x = Inception(256, 160, 320, 32, 128, 128)(x)
        x = max_pool(x)
        x = Inception(256, 160, 320, 32, 128, 128)(x)
        x = Inception(384, 192, 384, 48, 128, 128)(x)
        x = nn.Dropout(0.4, deterministic=deterministic)(x.mean(axis=(1, 2)))  # 7x7 average pool
        logits = nn.Dense(self.dout)(x)
        return (logits, aux1, aux2) if heads and not deterministic else logits
