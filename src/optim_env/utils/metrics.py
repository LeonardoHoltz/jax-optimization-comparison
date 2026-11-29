import jax.numpy as jnp
import jax

@jax.jit
def accuracy(logits, targets):
    """Calculates accuracy for classification tasks."""
    preds = jnp.argmax(logits, axis=-1)
    return jnp.mean(preds == targets)

@jax.jit
def top5_accuracy(logits, targets):
    """Fraction of rows whose label is among the 5 highest logits (ImageNet's headline metric)."""
    return jnp.mean(jnp.any(jax.lax.top_k(logits, 5)[1] == targets[:, None], axis=-1))

@jax.jit
def mse(preds, targets):
    """Calculates Mean Squared Error for regression tasks."""
    return jnp.mean(jnp.square(preds - targets))

@jax.jit
def mae(preds, targets):
    """Calculates Mean Absolute Error for regression tasks."""
    return jnp.mean(jnp.abs(preds - targets))
