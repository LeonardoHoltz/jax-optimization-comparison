import inspect

import jax
import jax.numpy as jnp
import optax
from evosax.algorithms.distribution_based.base import DistributionBasedAlgorithm
from evosax.algorithms.population_based.base import PopulationBasedAlgorithm


def build_strategy(strategy_cls, solution, population_size, init_std, learning_rate, key):
    """Builds an evosax strategy around `solution` (flat weights).
    Returns (strategy, params, state, key)."""
    init_args = inspect.signature(strategy_cls.__init__).parameters
    kwargs = {"population_size": population_size, "solution": solution}
    if "std_schedule" in init_args:
        # Population-based: decay, or mutants random-walk away. Distribution-based: constant,
        # because a shrinking std inflates the gradient estimate.
        if issubclass(strategy_cls, PopulationBasedAlgorithm):
            kwargs["std_schedule"] = optax.exponential_decay(
                init_value=init_std, transition_steps=20, decay_rate=0.01, end_value=init_std * 0.01
            )
        else:
            kwargs["std_schedule"] = optax.constant_schedule(init_std)
    if "optimizer" in init_args:
        # Algorithms that step along an estimated gradient (Open_ES, PGPE, SNES, ARS).
        kwargs["optimizer"] = optax.sgd(learning_rate=learning_rate)
    strategy = strategy_cls(**kwargs)
    params = strategy.default_params

    if isinstance(strategy, DistributionBasedAlgorithm):
        # CMA-ES family: the spread enters through std_init.
        if hasattr(params, "std_init"):
            params = params.replace(std_init=init_std)
        state = strategy.init(key, solution, params)
    elif isinstance(strategy, PopulationBasedAlgorithm):
        # Noisy copies: identical ones give PSO zero velocity forever.
        key, pop_key = jax.random.split(key)
        noise = init_std * jax.random.normal(pop_key, (strategy.population_size, solution.shape[0]))
        init_fitness = jnp.full(strategy.population_size, jnp.inf)
        state = strategy.init(key, solution[None, :] + noise, init_fitness, params)
    return strategy, params, state, key
