import jax.numpy as jnp
import optax

def l2_loss(pred, y):
    if pred.ndim > y.ndim:
        pred = pred.reshape(y.shape)
    loss = optax.l2_loss(pred, y)
    return jnp.mean(loss)

def cross_entropy_loss(logits, y):
    loss = optax.softmax_cross_entropy_with_integer_labels(logits, y)
    return jnp.mean(loss)

def aux_cross_entropy_loss(pred, y, aux_weight=0.3):
    """Cross-entropy for models with auxiliary classifiers (GoogLeNet): pred is the main
    logits alone, or (main, *aux) in training, where each aux loss counts aux_weight."""
    if not isinstance(pred, tuple):
        return cross_entropy_loss(pred, y)
    main, *aux = pred
    return cross_entropy_loss(main, y) + aux_weight * sum(cross_entropy_loss(a, y) for a in aux)

def binary_cross_entropy_loss(logits, y):
    loss = optax.sigmoid_binary_cross_entropy(logits, y)
    return jnp.mean(loss)