import jax.numpy as jnp
import numpy as np
from optim_env.utils.metrics import accuracy, evaluate_batches, mse, mae

def test_accuracy():
    logits = jnp.array([
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, 0.0, 0.0]
    ])
    targets = jnp.array([0, 1, 2, 1]) # last one is wrong
    acc = accuracy(logits, targets)
    assert np.isclose(acc, 0.75)

def test_mse():
    preds = jnp.array([1.0, 2.0, 3.0])
    targets = jnp.array([1.5, 2.5, 3.5])
    val = mse(preds, targets)
    assert np.isclose(val, 0.25)

def test_mae():
    preds = jnp.array([1.0, 2.0, 3.0])
    targets = jnp.array([1.5, 2.5, 3.5])
    val = mae(preds, targets)
    assert np.isclose(val, 0.5)


def test_evaluate_batches_weights_by_rows():
    # Batches of 3 and 1 rows: a plain mean of batch means would give the 1-row batch 3x weight.
    logits = {3: jnp.eye(6)[jnp.array([0, 1, 2])], 1: jnp.eye(6)[jnp.array([5])]}
    batches = [(None, jnp.array([0, 1, 4])), (None, jnp.array([5]))]
    eval_fn = lambda X, y: (jnp.float32(len(y)), logits[len(y)])  # loss = batch size
    loss, acc, top5 = evaluate_batches(eval_fn, batches, num_classes=6)
    assert np.isclose(loss, (3 * 3 + 1 * 1) / 4)
    assert np.isclose(acc, 3 / 4)  # rows 0, 1 and 5 right, row 2 wrong
    assert np.isclose(top5, 4 / 4)
    assert evaluate_batches(eval_fn, batches[:1], num_classes=0)[1:] == (None, None)  # regression
