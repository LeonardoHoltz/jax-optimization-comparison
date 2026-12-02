from lerna.utils import instantiate, get_class
import json
import math
import jax
import jax.numpy as jnp
from jax.flatten_util import ravel_pytree
from optim_env.utils.metrics import evaluate_batches
from flax.serialization import from_state_dict
from optim_env.jax_env.trainers.base_trainer import BaseTrainer
from optim_env.jax_env.trainers.es_strategy import build_strategy

class ESTrainer(BaseTrainer):
    """Trains a model with an evosax evolution strategy. One update per generation, no
    epochs: each generation scores the whole population on the training set (or on one
    random mini-batch, with fitness_batch_size)."""

    def __init__(self, cfg):
        super().__init__(cfg)
        self.key = jax.random.PRNGKey(cfg.seed)

        self.logger.info(" => Creating dataset ...")
        self.prepare_dataset()
        self.logger.info(" => Creating model ...")
        self.prepare_model()
        if self.streaming:
            self.state = self.dp.replicate(self.state)
        self.logger.info(" => Creating loss fn ...")
        self.prepare_loss_fn()
        self.logger.info(" => Compiling JIT functions ...")
        self._compile()
        self.best_fitness = float('inf')
        self.best_params = None

    def _batch_sampler(self):
        """key -> (X, y) for one generation."""
        # The whole population is scored at once (vmap); for images or text the full
        # training set won't fit in GPU memory, hence fitness_batch_size.
        if self.streaming:
            return None  # train_step gets each batch from the loader instead
        fitness_batch_size = self.cfg.get("fitness_batch_size", None)
        n_train = self.train_X.shape[0]
        if fitness_batch_size is None or fitness_batch_size >= n_train:
            return lambda key: (self.train_X, self.train_y)
        batch_size = int(fitness_batch_size)
        self.logger.info(f"ES fitness on random mini-batches of {batch_size} (train n={n_train})")

        def sample(key):
            # One batch per generation, shared by every candidate, so they're ranked on
            # the same data.
            idx = jax.random.choice(key, n_train, (batch_size,), replace=False)
            return self.train_X[idx], self.train_y[idx]
        return sample

    def _eval_step(self, params, X, y):
        params = self.unravel_fn(params)
        logits = self.model.apply(params, X, deterministic=True)
        return self.loss_fn(logits, y), logits

    def _compile(self):
        sample_batch = self._batch_sampler()

        def loss_fn(params, X, y):
            params = self.unravel_fn(params)
            # Dropout off: a candidate's fitness must depend on its weights only.
            pred = self.model.apply(params, X, deterministic=True)
            return self.loss_fn(pred, y)

        def train_step(key, state, X=None, y=None):
            key, key_ask, key_tell, key_batch = jax.random.split(key, 4)
            if X is None:  # streaming datasets pass the batch in instead
                X, y = sample_batch(key_batch)

            # Search center's loss on this batch before the update: comparable to val/loss.
            center_loss = self._eval_step(self._get_current_params(state), X, y)[0]
            population, state = self.strategy.ask(
                key_ask,
                state,
                self.params
            )
            score = lambda member: loss_fn(member, X, y)
            # population_chunk: members scored at once, so large populations fit in memory.
            chunk = self.cfg.get("population_chunk")
            fitness = jax.lax.map(score, population, batch_size=chunk) if chunk else jax.vmap(score)(population)
            state, _ = self.strategy.tell(
                key_tell,
                population,
                fitness,
                state,
                self.params
            )
            return key, state, fitness, center_loss

        self.train_step = jax.jit(train_step)
        self.eval_step = jax.jit(self._eval_step)

    def fit(self):
        self.curve = []  # [generation, val loss, val accuracy], one row per evaluation
        first = self._resume()
        for self.gen in range(first, self.cfg.generations):
            self.key, self.state, fitness, center_loss = self.train_step(self.key, self.state, *self._train_batch())
            # fitness_* scores noisy population members; train/loss is the center.
            self.writer.add_scalar("train/loss", float(center_loss), self.gen)
            fitness_min = float(fitness.min())
            fitness_mean = float(fitness.mean())
            self.writer.add_scalar(
                "train/fitness_min",
                fitness_min,
                self.gen
            )
            self.writer.add_scalar(
                "train/fitness_mean",
                fitness_mean,
                self.gen
            )
            self.logger.info(
                f"Generation {self.gen} | train fitness min={fitness_min:.4f}"
            )

            # The last generation is checked too, so its weights can become the checkpoint.
            if self.gen % self.cfg.get("eval_every_gen", 10) == 0 or self.gen == self.cfg.generations - 1:
                params = self._get_current_params(self.state)
                val_loss, val_acc, val_top5 = self.evaluate(params)
                self.log_val(self.gen, val_loss, val_acc, val_top5)
                self.curve.append([self.gen, val_loss, val_acc])
                self.logger.info(f"Generation {self.gen} | val loss={val_loss:.4f}" + (f" accuracy={val_acc:.4f}" if val_acc is not None else ""))

                # Picked on validation, not evosax's best_solution (luckiest batch). NaN keeps the first.
                if self.best_params is None or val_loss < self.best_fitness:
                    self.best_fitness = float("inf") if math.isnan(val_loss) else val_loss
                    self.best_params = params
                    self.logger.info(f"Generation {self.gen} | New best val loss: {val_loss:.4f}")
                    if self.streaming:
                        self.save_best(self.unravel_fn(params))  # long runs: a crash keeps the best so far
                self.write_resume({
                    "state": self.state, "key": self.key, "gen": self.gen + 1, "best_params": self.best_params,
                    "best_fitness": self.best_fitness, "curve": json.dumps(self.curve),
                })

        self.finish(self.unravel_fn(self.best_params),
                    {"best_val_loss": self.best_fitness, "generations": self.cfg.generations, "curve": self.curve})

    def _resume(self):
        """Restores the last resume point (saved at each evaluation); returns the first
        generation to run."""
        raw = self.read_resume()
        if raw is None:
            return 0
        self.state = from_state_dict(self.state, raw["state"])
        if self.streaming:
            self.state = self.dp.replicate(self.state)
        self.key, self.best_params = jnp.asarray(raw["key"]), jnp.asarray(raw["best_params"])
        self.best_fitness, self.curve = float(raw["best_fitness"]), json.loads(raw["curve"])
        first = int(raw["gen"])
        if self.streaming:
            # Not the exact batch position, but a fresh shuffle instead of replaying epoch 0.
            self.train_ds.epoch = first // len(self.train_ds) + 1
        self.logger.info(f"Resuming from {self.resume_path} at generation {first}")
        return first

    def evaluate(self, params_flat):
        return evaluate_batches(lambda X, y: self.eval_step(params_flat, X, y), self._val_batches(), self.num_classes)

    def _train_batch(self):
        """Arguments for train_step: the loader's next batch, or none (sampled on the GPU)."""
        return self.dp.put_batch(next(self.train_batches)) if self.streaming else ()

    def _val_batches(self):
        if self.streaming:
            return (self.dp.put_batch(b) for b in self.val_loader)
        # eval_batch_size: rows per forward pass, for models whose activations don't fit at once.
        step = self.cfg.get("eval_batch_size") or len(self.val_y)
        return ((self.val_X[i:i + step], self.val_y[i:i + step]) for i in range(0, len(self.val_y), step))

    def _get_current_params(self, state):
        """The candidate `fit` validates: the search mean for distribution-based
        algorithms, the current population's best member for population-based ones."""
        if hasattr(state, "mean"):
            return state.mean
        return state.population[jnp.argmin(state.fitness)]

    def prepare_dataset(self):
        dataset_manager = instantiate(self.cfg.dataset)
        self.train_ds = dataset_manager.get_train_ds()
        self.streaming = getattr(dataset_manager, "streaming", False)
        if self.streaming:
            # Too big for GPU memory: each generation takes the loader's next batch instead.
            def forever(loader):
                while True:
                    yield from loader
            self.train_batches = forever(dataset_manager.get_train_loader(self.train_ds))
            self.val_loader = dataset_manager.get_val_loader(dataset_manager.get_val_ds())
            return
        if self.dp.n > 1:
            self.logger.warning(f"{self.dp.n} GPUs visible, but in-memory ES runs on the first one only")
        # Device arrays: the jitted train_step indexes them with a traced index.
        self.train_X = jnp.asarray(self.train_ds.X)
        self.train_y = jnp.asarray(self.train_ds.y)
        self.val_ds = dataset_manager.get_val_ds()
        self.val_X = jnp.asarray(self.val_ds.X)
        self.val_y = jnp.asarray(self.val_ds.y)

    def _init_solution(self):
        """Builds self.model and self.unravel_fn; returns the initial weights as one vector."""
        self.model = instantiate(self.cfg.model)
        dummy_x = jnp.zeros((1, *self.train_ds.input_shape))
        self.key, init_key = jax.random.split(self.key)
        solution, self.unravel_fn = ravel_pytree(self.model.init(init_key, dummy_x))
        return solution

    def prepare_model(self):
        solution = self._init_solution()

        # Search spread matched to the network's weight scale; evosax's default 1.0 is far too big.
        init_std = float(jnp.std(solution)) * float(self.cfg.get("init_std_multiplier", 1.0))
        self.logger.info(f"ES init_std (matched to model's own weight scale): {init_std:.6g}")

        self.strategy, self.params, self.state, self.key = build_strategy(
            get_class(self.cfg.optimizer._target_),
            solution,
            self.cfg.optimizer.population_size,
            init_std,
            float(self.cfg.get("es_learning_rate", 1e-3)),
            self.key,
        )

    def prepare_loss_fn(self):
        self.loss_fn = instantiate(self.cfg.loss)
