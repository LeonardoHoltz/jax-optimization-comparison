from lerna.utils import instantiate
import logging
import jax
import jax.numpy as jnp
import numpy as np
from flax.training import train_state
from torch.utils.tensorboard import SummaryWriter
from lerna.core.hydra_config import HydraConfig
import json
import math
import os
import time
from optim_env.utils.metrics import accuracy, top5_accuracy
from optim_env.utils.sharding import DataParallel
from flax.serialization import from_state_dict
from optim_env.utils.checkpointing import save_checkpoint, save_resume, load_resume

class SGDTrainer:
    def __init__(self, cfg):
        self.cfg = cfg
        self.logger = logging.getLogger(cfg.exp_name)
        output_log_dir = HydraConfig.get().runtime.output_dir
        self.writer = SummaryWriter(output_log_dir)

        self.rng = jax.random.PRNGKey(cfg.seed)

        self.logger.info(jax.devices())
        self.dp = DataParallel()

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

            # For jax environments, the reference to the model through the training
            # is done using the state rather to the model object itself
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
        # patience: stop after this many epochs without a better val loss (TabM uses 16).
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
            self.writer.add_scalar("val/loss", val_loss, self.epoch)
            if val_acc is not None:
                self.writer.add_scalar("val/accuracy", val_acc, self.epoch)
            if val_top5 is not None:
                self.writer.add_scalar("val/top5_accuracy", val_top5, self.epoch)
            self.logger.info(f"Epoch {self.epoch} | val loss={val_loss:.4f}" + (f" accuracy={val_acc:.4f}" if val_acc is not None else ""))

            if self.best_state is None or val_loss < self.best_loss:
                self.best_loss = float("inf") if math.isnan(val_loss) else val_loss
                self.best_state = self.state
                self.best_epoch = self.epoch
                stale = 0
                self.logger.info(f"Epoch {self.epoch} | New best val loss: {val_loss:.4f}")
                if self.cfg.get("save_checkpoint", True):
                    # Saved now, not only at the end, so a crash days into a run keeps it.
                    save_checkpoint(self.best_state, os.path.join(self.cfg.save_path, "best_model.msgpack"))
            else:
                stale += 1
                if patience is not None and stale >= patience:
                    self.logger.info(f"Early stop at epoch {self.epoch}: no improvement for {patience} epochs")
                    break
            self._save_resume(stale)

        if self.cfg.get("save_checkpoint", True):
            checkpoint_path = os.path.join(self.cfg.save_path, "best_model.msgpack")
            save_checkpoint(self.best_state, checkpoint_path)
            self.logger.info(f"Final best model saved to {checkpoint_path}")

        # Read by tools/hpo.py and the study report.
        with open(os.path.join(self.cfg.save_path, "metrics.json"), "w") as f:
            json.dump({"best_val_loss": self.best_loss, "best_epoch": self.best_epoch,
                       "epochs_run": self.epoch + 1}, f)
        if os.path.exists(self.resume_path):
            os.remove(self.resume_path)  # finished; metrics.json marks it done

        self.writer.close()

    @property
    def resume_path(self):
        return os.path.join(self.cfg.save_path, "resume.msgpack")

    def _save_resume(self, stale):
        if self.cfg.get("save_checkpoint", True) and self.cfg.get("resume", True):
            save_resume(self.resume_path, {
                "state": self.state, "best_state": self.best_state, "rng": self.rng, "epoch": self.epoch + 1,
                "best_loss": self.best_loss, "best_epoch": self.best_epoch, "stale": stale,
            })

    def _resume(self):
        """Restores the last resume point; returns (first epoch to run, stale count)."""
        raw = load_resume(self.resume_path) if self.cfg.get("save_checkpoint", True) and self.cfg.get("resume", True) else None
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
        # Batch means weighted by batch size: the last batch is usually smaller, and an
        # unweighted mean would over-count its rows.
        losses = []
        accs = []
        top5s = []
        sizes = []
        is_classification = self.cfg.dataset.num_classes and self.cfg.dataset.num_classes > 0
        for x, y in self.val_loader:
            x, y = self.dp.put_batch((x, y))
            loss, logits = self.eval_step(self.state, x, y)
            losses.append(loss)
            sizes.append(len(y))

            if is_classification and (y.ndim == 1 or (y.ndim == 2 and y.shape[1] > 1)):
                accs.append(accuracy(logits, y))
                if y.ndim == 1 and self.cfg.dataset.num_classes > 5:
                    top5s.append(top5_accuracy(logits, y))

        avg_loss = float(np.average(jnp.stack(losses), weights=sizes))
        avg_acc = float(np.average(jnp.stack(accs), weights=sizes)) if accs else None
        avg_top5 = float(np.average(jnp.stack(top5s), weights=sizes)) if top5s else None

        return avg_loss, avg_acc, avg_top5
    
    def run_train_epoch(self):
        losses = []
        for x, y in self.train_loader:
            x, y = self.dp.put_batch((x, y))
            self.rng, dropout_rng = jax.random.split(self.rng)
            self.state, loss = self.train_step(self.state, x, y, dropout_rng)
            losses.append(loss)
        # Pulled to the host once per epoch, not per step: a float() inside the loop would
        # make the CPU wait for the GPU every step and lose JAX's async dispatch.
        losses = np.asarray(jnp.stack(losses))
        first_step = self.epoch * len(self.train_loader)
        for i, loss_value in enumerate(losses):
            self.writer.add_scalar("train/loss_step", float(loss_value), first_step + i)
        return losses.mean()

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
