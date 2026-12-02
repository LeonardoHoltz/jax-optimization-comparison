import json
import logging
import os

import jax
from lerna.core.hydra_config import HydraConfig
from omegaconf import OmegaConf
from torch.utils.tensorboard import SummaryWriter

from optim_env.utils.checkpointing import load_resume, save_checkpoint, save_resume
from optim_env.utils.sharding import DataParallel


# Settings a resumed run may change: budget, eval cadence and where it runs.
RESUMABLE_CHANGES = ("generations", "epochs", "eval_every_gen", "gpus", "resume")


class BaseTrainer:
    """Logging, GPU placement and the run-folder files every JAX trainer shares."""

    streaming = False  # prepare_dataset turns it on for datasets streamed from disk

    def __init__(self, cfg):
        self.cfg = cfg
        self.num_classes = cfg.dataset.num_classes  # 0 for regression
        self.logger = logging.getLogger(cfg.exp_name)
        self.writer = SummaryWriter(HydraConfig.get().runtime.output_dir)
        self.logger.info(jax.devices())
        self.dp = DataParallel()

    @property
    def persist(self):
        return self.cfg.get("save_checkpoint", True)  # HPO trials turn it off

    @property
    def resume_path(self):
        return os.path.join(self.cfg.save_path, "resume.msgpack")

    def _settings(self):
        cfg = OmegaConf.to_container(self.cfg, resolve=True)
        return json.dumps({k: v for k, v in cfg.items() if k not in RESUMABLE_CHANGES}, sort_keys=True)

    def read_resume(self):
        if not (self.persist and self.cfg.get("resume", True)):
            return None
        raw = load_resume(self.resume_path)
        if raw is not None and raw.get("settings", self._settings()) != self._settings():
            raise RuntimeError(f"{self.resume_path} was saved with different settings. Delete it to start "
                               "over, or pass resume=false.")
        return raw

    def write_resume(self, parts):
        if self.persist and self.cfg.get("resume", True):
            save_resume(self.resume_path, {**parts, "settings": self._settings()})

    def save_best(self, model):
        if self.persist:
            save_checkpoint(model, os.path.join(self.cfg.save_path, "best_model.msgpack"))

    def log_val(self, step, loss, acc, top5):
        for name, value in (("loss", loss), ("accuracy", acc), ("top5_accuracy", top5)):
            if value is not None:
                self.writer.add_scalar(f"val/{name}", value, step)

    def finish(self, best_model, metrics):
        """Saves the best model and metrics.json (read by tools/hpo.py), then drops the resume point."""
        self.save_best(best_model)
        with open(os.path.join(self.cfg.save_path, "metrics.json"), "w") as f:
            json.dump(metrics, f)
        if os.path.exists(self.resume_path):
            os.remove(self.resume_path)
        self.writer.close()
