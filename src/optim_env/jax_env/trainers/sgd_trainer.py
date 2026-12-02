from lerna.utils import instantiate
import jax
import jax.numpy as jnp
from flax.training import train_state
import math
import time
from optim_env.utils.metrics import evaluate_batches
from flax.serialization import from_state_dict
from optim_env.jax_env.trainers.base_trainer import BaseTrainer

class SGDTrainer(BaseTrainer):
    def __init__(self, cfg):
        super().__init__(cfg)
        self.rng = jax.random.PRNGKey(cfg.seed)

        self.logger.info(" => Creating dataset ...")
        self.prepare_dataset()
        self.logger.info(" => Creating model ...")
        self.prepare_model()
        self.logger.info(" => Creating loss fn ...")
        self.prepare_loss_fn()
        self.logger.info(" => Compiling JIT functions ...")
        self._compile()
        self.best_loss = float('inf')
        self.best_state = None
        self.best_epoch = None

    def _compile(self):
        def train_step(state, x, y, dropout_rng):
            def apply_loss_fn(params):
                pred = state.apply_fn(
                    params, x, deterministic=False, rngs={"dropout": dropout_rng}
                )
                return self.loss_fn(pred, y)

            loss, grads = jax.value_and_grad(apply_loss_fn)(state.params)
            state = state.apply_gradients(grads=grads)
            return state, loss
        self.train_step = jax.jit(train_step)

        def eval_step(state, x, y):
            pred = state.apply_fn(state.params, x, deterministic=True)
            loss = self.loss_fn(pred, y)
            return loss, pred

        self.eval_step = jax.jit(eval_step)

    def fit(self):
        # patience: stop after this many epochs without a better val loss.
        # null trains for the full `epochs`.
        patience = self.cfg.get("patience", None)
        first, stale = self._resume()
        self.epoch = first - 1  # for epochs_run, if the resume point was the last epoch
        for self.epoch in range(first, self.cfg.epochs):
            start = time.time()
            epoch_train_loss = float(self.run_train_epoch())
            self.logger.info(f"Epoch {self.epoch} | train={epoch_train_loss:.4f}")
            self.writer.add_scalar("train/loss_epoch", epoch_train_loss, self.epoch)
            self.writer.add_scalar("train/epoch_seconds", time.time() - start, self.epoch)

            val_loss, val_acc, val_top5 = self.evaluate()
            self.log_val(self.epoch, val_loss, val_acc, val_top5)
            self.logger.info(f"Epoch {self.epoch} | val loss={val_loss:.4f}" + (f" accuracy={val_acc:.4f}" if val_acc is not None else ""))

            if self.best_state is None or val_loss < self.best_loss:
                self.best_loss = float("inf") if math.isnan(val_loss) else val_loss
                self.best_state = self.state
                self.best_epoch = self.epoch
                stale = 0
                self.logger.info(f"Epoch {self.epoch} | New best val loss: {val_loss:.4f}")
                self.save_best(self.best_state)  # now, so a crash days into a run keeps it
            else:
                stale += 1
                if patience is not None and stale >= patience:
                    self.logger.info(f"Early stop at epoch {self.epoch}: no improvement for {patience} epochs")
                    break
            self.write_resume({
                "state": self.state, "best_state": self.best_state, "rng": self.rng, "epoch": self.epoch + 1,
                "best_loss": self.best_loss, "best_epoch": self.best_epoch, "stale": stale,
            })

        self.finish(self.best_state, {"best_val_loss": self.best_loss, "best_epoch": self.best_epoch,
                                      "epochs_run": self.epoch + 1})

    def _resume(self):
        """Restores the last resume point; returns (first epoch to run, stale count)."""
        raw = self.read_resume()
        if raw is None:
            return 0, 0
        self.state = self.dp.replicate(from_state_dict(self.state, raw["state"]))
        self.best_state = self.dp.replicate(from_state_dict(self.state, raw["best_state"]))
        self.rng = raw["rng"]
        self.best_loss, self.best_epoch = float(raw["best_loss"]), int(raw["best_epoch"])
        first = int(raw["epoch"])
        # Streaming datasets reshuffle by epoch number; carry on from the right one.
        # shortcut: in-memory datasets restart their shuffle sequence, so a resumed run sees
        # different batch orders than an uninterrupted one. Fine for results, not bit-exact.
        if hasattr(self.train_ds, "epoch"):
            self.train_ds.epoch = first
        self.logger.info(f"Resuming from {self.resume_path} at epoch {first}")
        return first, int(raw["stale"])

    def evaluate(self):
        batches = (self.dp.put_batch(b) for b in self.val_loader)
        return evaluate_batches(lambda X, y: self.eval_step(self.state, X, y), batches, self.num_classes)
    
    def run_train_epoch(self):
        every = max(1, len(self.train_loader) // 100)  # about 100 tensorboard points per epoch
        total, logged = 0.0, []
        for i, (x, y) in enumerate(self.train_loader):
            x, y = self.dp.put_batch((x, y))
            self.rng, dropout_rng = jax.random.split(self.rng)
            self.state, loss = self.train_step(self.state, x, y, dropout_rng)
            total = total + loss
            if i % every == 0:
                logged.append((i, loss))
        # Read back once per epoch, not per step: a float() inside the loop would make the
        # CPU wait for the GPU every step and lose JAX's async dispatch.
        first_step = self.epoch * len(self.train_loader)
        for j, loss in logged:
            self.writer.add_scalar("train/loss_step", float(loss), first_step + j)
        return total / (i + 1)

    def prepare_dataset(self):
        dataset_manager = instantiate(self.cfg.dataset)
        self.train_ds = dataset_manager.get_train_ds()
        self.val_ds = dataset_manager.get_val_ds()
        self.train_loader = dataset_manager.get_train_loader(self.train_ds)
        self.val_loader = dataset_manager.get_val_loader(self.val_ds)

    def prepare_model(self):
        self.model = instantiate(self.cfg.model)
        dummy_x = jnp.zeros((1, *self.train_ds.input_shape))
        self.rng, init_rng = jax.random.split(self.rng)

        params = self.model.init(init_rng, dummy_x)
        optimizer = instantiate(self.cfg.optimizer)
        self.state = self.dp.replicate(train_state.TrainState.create(
            apply_fn=self.model.apply,
            params=params,
            tx=optimizer,
        ))
    
    def prepare_loss_fn(self):
        self.loss_fn = instantiate(self.cfg.loss)
