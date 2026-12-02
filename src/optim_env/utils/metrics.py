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

def evaluate_batches(eval_fn, batches, num_classes):
    """Row-weighted mean loss, accuracy and top-5 accuracy over (X, y) batches.
    eval_fn(X, y) -> (loss, logits). Accuracy is None for regression; top-5 needs > 5 classes."""
    n, loss_sum, acc_sum, top5_sum = 0, 0.0, None, None
    for X, y in batches:
        loss, logits = eval_fn(X, y)
        n, loss_sum = n + len(y), loss_sum + loss * len(y)
        if num_classes and (y.ndim == 1 or (y.ndim == 2 and y.shape[1] > 1)):
            acc_sum = (acc_sum or 0.0) + accuracy(logits, y) * len(y)
            if y.ndim == 1 and num_classes > 5:
                top5_sum = (top5_sum or 0.0) + top5_accuracy(logits, y) * len(y)
    mean = lambda total: None if total is None else float(total / n)
    return mean(loss_sum), mean(acc_sum), mean(top5_sum)

@jax.jit
def mse(preds, targets):
    """Calculates Mean Squared Error for regression tasks."""
    return jnp.mean(jnp.square(preds - targets))

@jax.jit
def mae(preds, targets):
    """Calculates Mean Absolute Error for regression tasks."""
    return jnp.mean(jnp.abs(preds - targets))
