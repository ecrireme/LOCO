"""
run jobs
"""

import os

os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

# torch.set_default_dtype(torch.bfloat16)
# torch.backends.cudnn.benchmark = True
# # turn on TF32 for Ampere GPUs
# if torch.cuda.is_available() and torch.cuda.get_device_properties(0).major >= 8:
#     torch.backends.cuda.matmul.allow_tf32 = True
#     torch.backends.cudnn.allow_tf32 = True

import hydra
import torch
import wandb
from omegaconf import DictConfig, OmegaConf
from wandb.sdk.wandb_run import Run

from app import AppClass
from utils import function, manager

# Workaround for cusolver/cublas init errors on B200
_orig_linalg_inv = torch.linalg.inv


def _safe_inv(input, *args, **kwargs):
    if input.is_cuda:
        return _orig_linalg_inv(input.cpu(), *args, **kwargs).to(input.device)
    return _orig_linalg_inv(input, *args, **kwargs)


torch.linalg.inv = _safe_inv
torch.inverse = lambda input, *args, **kwargs: _safe_inv(input, *args, **kwargs)


@hydra.main(version_base=None, config_path=".")
def main(cfg: DictConfig) -> None:
    cfg = manager.customize_cfg(cfg)
    os.makedirs(cfg.log.dir, exist_ok=True)

    # make temp directory
    os.makedirs(cfg.log.temp.dir, exist_ok=True)
    os.environ["WANDB_CACHE_DIR"] = os.path.join(cfg.log.temp.dir, "wandb_cache")

    # copy codes
    if not cfg.system.debug or getattr(cfg, "save_code", False):
        manager.copy_codes(os.path.join(cfg.log.dir, "code"))

    # set wandb dir
    wandb_run = None
    if not cfg.wandb.offline:
        wandb_run: Run = manager.wandb_init(
            entity=cfg.wandb.entity,
            project=cfg.log.project,
            group=cfg.log.group,
            name=cfg.log.name,
            dir=cfg.log.dir,
            config=OmegaConf.to_object(cfg),  # type: ignore
            resume="auto",
            settings=wandb.Settings(_service_wait=3600),
        )

    # set dask scheduler
    manager.set_dask_config(cfg)

    manager.welcome_message(cfg, wandb_run, detailed=False)
    cfg.system.seed = manager.seed_everything(cfg.system.seed)

    method: AppClass = function.import_class("app." + cfg.app.cls)(cfg)
    method.load_dataset()
    method.load_model()
    method.run()

    manager.finish_message(cfg)


if __name__ == "__main__":
    # torch.set_float32_matmul_precision("high")
    main()
