import json

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from optim_env.jax_env.models.linear import Linear
from optim_env.jax_env.trainers.es_trainer import ESTrainer
from optim_env.utils.checkpointing import load_checkpoint
from trainer_helpers import build_trainer


def make_trainer(algorithm, tmp_path, generations=5):
    """Tiny regression data, a Linear model."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(32, 3)).astype(np.float32)
    y = X @ np.array([1.0, -2.0, 0.5], dtype=np.float32)
    return build_trainer(
        ESTrainer, tmp_path, X, y, n_train=24, generations=generations,
        model={"_target_": "optim_env.jax_env.models.linear.Linear", "dout": 1},
        optimizer={"_target_": f"evosax.algorithms.{algorithm}", "population_size": 8},
    )


def test_population_based_std_decays_but_distribution_based_stays_constant(tmp_path):
    # Open_ES's std divides its gradient estimate twice; decaying it blew val loss up to
    # millions. SimpleGA's std is the raw mutation size and must shrink to stop drift.
    ga = make_trainer("SimpleGA", tmp_path / "ga")
    es = make_trainer("Open_ES", tmp_path / "es")

    ga_start, ga_late = float(ga.strategy.std_schedule(0)), float(ga.strategy.std_schedule(100))
    es_start, es_late = float(es.strategy.std_schedule(0)), float(es.strategy.std_schedule(100))

    assert ga_late == pytest.approx(0.01 * ga_start, rel=1e-3)
    assert es_late == pytest.approx(es_start)
    assert 0 < es_start < 1.0  # model-matched scale, not evosax's generic 1.0


def test_pso_starts_with_a_diverse_population(tmp_path):
    # Identical particles make every PSO velocity term zero forever.
    pso = make_trainer("PSO", tmp_path)
    assert float(pso.state.population.std(axis=0).mean()) > 0


@pytest.mark.parametrize("algorithm", ["Sep_CMA_ES", "SimpleGA"])
def test_saved_checkpoint_is_the_one_validation_picked(tmp_path, algorithm):
    trainer = make_trainer(algorithm, tmp_path)
    trainer.fit()

    metrics = json.loads((tmp_path / "metrics.json").read_text())
    template = Linear(dout=1).init(jax.random.PRNGKey(0), jnp.zeros((1, 3)))
    saved = load_checkpoint(template, tmp_path / "best_model.msgpack")
    pred = Linear(dout=1).apply(saved, trainer.val_X)
    saved_val_loss = float(trainer.loss_fn(pred, trainer.val_y))

    assert saved_val_loss == pytest.approx(metrics["best_val_loss"], rel=1e-5)


def test_population_chunk_scores_the_same_as_one_vmap(tmp_path):
    whole, chunked = make_trainer("Open_ES", tmp_path / "a"), make_trainer("Open_ES", tmp_path / "b")
    chunked.cfg.population_chunk = 3  # 8 members: chunks of 3, 3 and 2
    chunked._compile()
    _, state_a, fitness_a, _ = whole.train_step(whole.key, whole.state)
    _, state_b, fitness_b, _ = chunked.train_step(chunked.key, chunked.state)
    np.testing.assert_allclose(fitness_a, fitness_b, rtol=1e-6)
    np.testing.assert_allclose(state_a.mean, state_b.mean, rtol=1e-6)


def test_eval_batch_size_gives_the_same_val_loss(tmp_path):
    trainer = make_trainer("Open_ES", tmp_path)  # 8 validation rows
    params = trainer._get_current_params(trainer.state)
    whole = trainer.evaluate(params)
    trainer.cfg.eval_batch_size = 3  # batches of 3, 3 and 2
    assert trainer.evaluate(params)[0] == pytest.approx(whole[0], rel=1e-6)


def test_resumed_run_ends_where_an_uninterrupted_one_does(tmp_path, monkeypatch):
    full = make_trainer("Sep_CMA_ES", tmp_path / "full", generations=20)
    full.fit()

    first = make_trainer("Sep_CMA_ES", tmp_path / "split", generations=10)
    monkeypatch.setattr(first, "finish", lambda *a: None)  # a crash: the resume point stays
    first.fit()
    assert (tmp_path / "split" / "resume.msgpack").exists()
    second = make_trainer("Sep_CMA_ES", tmp_path / "split", generations=20)  # budget may change
    second.fit()

    read = lambda d: json.loads((tmp_path / d / "metrics.json").read_text())
    assert read("split") == read("full")
    assert not (tmp_path / "split" / "resume.msgpack").exists()


def test_resume_refuses_a_point_saved_with_other_settings(tmp_path, monkeypatch):
    first = make_trainer("Sep_CMA_ES", tmp_path, generations=4)
    monkeypatch.setattr(first, "finish", lambda *a: None)
    first.fit()
    changed = make_trainer("Sep_CMA_ES", tmp_path, generations=4)
    changed.cfg.init_std_multiplier = 2.0
    with pytest.raises(RuntimeError, match="different settings"):
        changed.fit()
