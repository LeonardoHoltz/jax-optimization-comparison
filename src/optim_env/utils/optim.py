import jax
import optax


def adamw_clipped(learning_rate, weight_decay, max_norm=1.0):
    """AdamW with gradient-norm clipping, the TabM paper's training setup. A named
    function so runs get the label "adamw_clipped" instead of "chain"."""
    return optax.chain(optax.clip_by_global_norm(max_norm), optax.adamw(learning_rate, weight_decay=weight_decay))


def step_decay_sgd(learning_rate, momentum, weight_decay, decay_rate, decay_every_epochs, train_size, batch_size):
    """GoogLeNet's solver: SGD with momentum, the learning rate multiplied by decay_rate
    every decay_every_epochs, and Caffe-style L2 decay (added to the gradient) on weights
    only; Caffe's GoogLeNet sets decay_mult 0 on biases."""
    schedule = optax.exponential_decay(
        learning_rate, transition_steps=decay_every_epochs * train_size // batch_size,
        decay_rate=decay_rate, staircase=True,
    )
    weights_only = lambda params: jax.tree.map(lambda p: p.ndim > 1, params)
    return optax.chain(optax.add_decayed_weights(weight_decay, mask=weights_only), optax.sgd(schedule, momentum=momentum))
