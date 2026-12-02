import flax.linen as nn
import jax
import jax.numpy as jnp
import optax
from evosax.core.fitness_shaping import centered_rank_fitness_shaping_fn
from flax import traverse_util
from jax.flatten_util import ravel_pytree

from optim_env.jax_env.trainers.es_trainer import ESTrainer


def _is_dense_call(ctx):
    return isinstance(ctx.module, nn.Dense) and ctx.method_name == "__call__"


class EstimatorTrainer(ESTrainer):
    """ESTrainer for forward-only methods that estimate a gradient themselves and step
    with optax SGD instead of an evosax strategy. Subclasses define
    _estimate(params, key, X, y) -> (gradient pytree, losses to log)."""

    def prepare_model(self):
        solution = self._init_solution()
        self.optimizer = optax.sgd(
            float(self.cfg.get("es_learning_rate", 1e-3)), momentum=self.cfg.optimizer.get("momentum")
        )
        self.state = (solution, self.optimizer.init(solution))

    def _compile(self):
        sample_batch = self._batch_sampler()

        def train_step(key, state, X=None, y=None):
            solution, opt_state = state
            key, key_batch, key_noise = jax.random.split(key, 3)
            if X is None:  # streaming datasets pass the batch in instead
                X, y = sample_batch(key_batch)
            center_loss = self._eval_step(solution, X, y)[0]  # see ESTrainer
            grad, losses = self._estimate(self.unravel_fn(solution), key_noise, X, y)
            updates, opt_state = self.optimizer.update(ravel_pytree(grad)[0], opt_state, solution)
            return key, (optax.apply_updates(solution, updates), opt_state), losses, center_loss

        self.train_step = jax.jit(train_step)
        self.eval_step = jax.jit(self._eval_step)

    def _get_current_params(self, state):
        return state[0]


class EggrollTrainer(EstimatorTrainer):
    """EGGROLL (Sarkar et al. 2025): antithetic Open-ES whose noise on each Dense kernel
    is low-rank, E = A Bᵀ/√r. The forward adds σ(xA)Bᵀ to xW instead of building W + σE,
    so every candidate shares one copy of the kernels. Other parameters (biases, conv
    kernels, embeddings) get ordinary full-rank noise."""

    def prepare_model(self):
        super().prepare_model()
        if self.cfg.optimizer.population_size % 2:
            self.cfg.optimizer.population_size -= 1  # members come in ± pairs
            self.logger.warning(f"EGGROLL needs an even population; using {self.cfg.optimizer.population_size}")
        # Weight-space noise, matched to the model's own weight scale like ESTrainer's.
        self.sigma = float(jnp.std(self.state[0])) * float(self.cfg.get("init_std_multiplier", 1.0))
        self.logger.info(f"EGGROLL sigma={self.sigma:.6g} rank={self.cfg.optimizer.rank}")

    def _member_loss(self, params, eps, scale, X, y):
        """Loss of params + scale·eps, where eps holds (A, B) for each Dense kernel."""
        r = self.cfg.optimizer.rank
        flat = traverse_util.flatten_dict(params)
        perturbed = {k: v if isinstance(eps[k], tuple) else v + scale * eps[k] for k, v in flat.items()}

        def low_rank(f, args, kwargs, ctx):
            out = f(*args, **kwargs)
            if _is_dense_call(ctx):
                A, B = eps[("params", *ctx.module.path, "kernel")]
                out = out + scale / jnp.sqrt(r) * (args[0] @ A) @ B.T
            return out

        with nn.intercept_methods(low_rank):
            pred = self.model.apply(traverse_util.unflatten_dict(perturbed), X, deterministic=True)
        return self.loss_fn(pred, y)

    def _estimate(self, params, key, X, y):
        pairs, r = self.cfg.optimizer.population_size // 2, self.cfg.optimizer.rank
        flat = traverse_util.flatten_dict(params)
        noise = {}
        for k, key_k in zip(flat, jax.random.split(key, len(flat))):
            shape = flat[k].shape
            # shortcut: a 2-D kernel is taken to be a Dense one; true for every repo model.
            if k[-1] == "kernel" and len(shape) == 2:
                key_a, key_b = jax.random.split(key_k)
                noise[k] = (jax.random.normal(key_a, (pairs, shape[0], r)), jax.random.normal(key_b, (pairs, shape[1], r)))
            else:
                noise[k] = jax.random.normal(key_k, (pairs, *shape))

        # population_chunk: pairs scored at once, so large models fit in memory.
        chunk = self.cfg.get("population_chunk")
        def member_losses(scale):
            score = lambda e: self._member_loss(params, e, scale, X, y)
            return jax.lax.map(score, noise, batch_size=chunk) if chunk else jax.vmap(score)(noise)
        plus, minus = member_losses(self.sigma), member_losses(-self.sigma)
        # Centered ranks and Σ f̃ᵢεᵢ/(Nσ), as evosax's Open_ES does, so the two differ only in the noise.
        shaped = centered_rank_fitness_shaping_fn(None, jnp.concatenate([plus, minus]), None, None)
        d = (shaped[:pairs] - shaped[pairs:]) / (2 * pairs * self.sigma)
        grad = {
            k: jnp.einsum("n,nir,nor->io", d, *e) / jnp.sqrt(r) if isinstance(e, tuple) else jnp.tensordot(d, e, 1)
            for k, e in noise.items()
        }
        return traverse_util.unflatten_dict(grad), jnp.concatenate([plus, minus])


class DustTrainer(EstimatorTrainer):
    """DUST (github.com/qlabs-eng/dust): forward-only node perturbation. Each draw adds
    Gaussian noise to every Dense, Conv and Embed output, independently per example; the
    change in each example's loss times that noise estimates δ, the loss gradient at that
    output. Each layer's parameter gradient is then its own local linear map applied to δ
    (the vjp of that one layer, as in DUST's `reassemble`): xᵀδ for Dense, a scatter-add
    into the table for Embed. Conv isn't in the DUST repo; the same rule gives the
    correlation of input patches with δ."""

    SITES = (nn.Dense, nn.Conv, nn.Embed)

    def _estimate(self, params, key, X, y):
        draws, sigma = self.cfg.optimizer.population_size, float(self.cfg.optimizer.sigma)
        per_example = jax.vmap(lambda pred, t: self.loss_fn(pred[None], t[None]))

        def is_site(ctx):
            return isinstance(ctx.module, self.SITES) and ctx.method_name == "__call__"

        modules, inputs, outputs = {}, {}, {}

        def record(f, args, kwargs, ctx):
            out = f(*args, **kwargs)
            if is_site(ctx):
                path = ctx.module.path
                modules[path], inputs[path], outputs[path] = ctx.module.clone(parent=None), args[0], out
            return out

        with nn.intercept_methods(record):
            self.model.apply(params, X, deterministic=True)
        # Draws come in chunks of population_chunk, so large populations fit in memory. The
        # noise is regenerated from each chunk's key in both passes instead of being stored.
        chunk = self.cfg.get("population_chunk") or draws
        if draws % chunk:
            raise ValueError(f"population_size {draws} is not a multiple of population_chunk {chunk}")
        chunk_keys = key[None] if chunk == draws else jax.random.split(key, draws // chunk)

        def chunk_noise(k):
            keys = jax.random.split(k, len(outputs))
            return {path: jax.random.normal(kk, (chunk, *out.shape)) for (path, out), kk in zip(outputs.items(), keys)}

        def jittered_losses(a):
            def jitter(f, args, kwargs, ctx):
                out = f(*args, **kwargs)
                return out + sigma * a[ctx.module.path] if is_site(ctx) else out

            with nn.intercept_methods(jitter):
                return per_example(self.model.apply(params, X, deterministic=True), y)

        losses = jax.lax.map(lambda k: jax.vmap(jittered_losses)(chunk_noise(k)), chunk_keys).reshape(draws, -1)
        # Baseline: the draws' own mean, which keeps (draws-1)/draws of the signal.
        weights = (losses - losses.mean(0)) / (sigma * (draws - 1))

        def add_chunk(deltas, xs):
            k, w = xs
            a = chunk_noise(k)
            return {path: deltas[path] + jnp.einsum("nb,nb...->b...", w, a[path]) for path in deltas}, None

        zeros = {path: jnp.zeros_like(out) for path, out in outputs.items()}
        deltas, _ = jax.lax.scan(add_chunk, zeros, (chunk_keys, weights.reshape(len(chunk_keys), chunk, -1)))

        flat = traverse_util.flatten_dict(params)
        grad = {}
        for path, delta in deltas.items():  # delta: d loss_b / d output_b
            layer = traverse_util.unflatten_dict({k[len(path) + 1:]: v for k, v in flat.items() if k[1:len(path) + 1] == path})
            _, local_map = jax.vjp(lambda p, m=modules[path], x=inputs[path]: m.apply({"params": p}, x), layer)
            (layer_grad,) = local_map(delta / X.shape[0])
            grad.update({("params", *path, *k): v for k, v in traverse_util.flatten_dict(layer_grad).items()})
        if missing := set(flat) - set(grad):
            raise ValueError(f"DUST trainer handles Dense, Conv and Embed layers only; no estimate for {sorted(missing)}")
        return traverse_util.unflatten_dict(grad), losses.mean(1)


# Run labels: the optimizer config's _target_ names the algorithm (base/run_layout.yaml).
EGGROLL = EggrollTrainer
DUST = DustTrainer
