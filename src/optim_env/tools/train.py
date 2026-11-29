import lerna
from lerna.utils import instantiate
from omegaconf import DictConfig, OmegaConf
import logging
import os

from optim_env.resolvers import register_custom_resolvers

register_custom_resolvers()

@lerna.main(version_base=None, config_path="../configs", config_name="sgd_exp")
def main(config: DictConfig) -> None:

    log = logging.getLogger(config.exp_name)
    # gpus=[0,2] picks GPUs; null keeps CUDA_VISIBLE_DEVICES as launched. Must happen before
    # JAX first touches a GPU, which is inside the trainer. Several GPUs train data-parallel.
    if config.get("gpus") is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(str(g) for g in config.gpus)
    
    log.info("==> Showing Config ...")
    log.info(f"\n{OmegaConf.to_yaml(config, resolve=True)}")
    trainer = instantiate(config.trainer, cfg=config, _recursive_=False)
    trainer.fit()

if __name__ == "__main__":
    main()
