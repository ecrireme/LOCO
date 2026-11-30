import fnmatch
import os
import random
import re
import shutil
import socket
import tempfile
from datetime import datetime
from tempfile import TemporaryDirectory
from typing import Optional

import dask
import numpy as np
import rich
import torch
import wandb
from hydra.core.hydra_config import HydraConfig
from lightning.pytorch.utilities.rank_zero import rank_zero_only
from omegaconf import DictConfig, OmegaConf
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from wandb.sdk.wandb_run import Run

_temp_dir = None


def _is_ram_backed(path: str) -> bool:
    """True if `path` resides on a tmpfs/ramfs mount (i.e. consumes RAM, not disk).

    Writing temp files under such a mount counts against the container's memory
    cgroup limit and triggers OOM kills, so callers redirect TMPDIR off it.
    """
    try:
        path = os.path.realpath(path)
        best_mnt, fstype = "", ""
        with open("/proc/self/mounts") as f:
            for line in f:
                parts = line.split()
                if len(parts) < 3:
                    continue
                mnt, typ = parts[1], parts[2]
                if (path == mnt or path.startswith(mnt.rstrip("/") + "/")) and len(mnt) >= len(
                    best_mnt
                ):
                    best_mnt, fstype = mnt, typ
        return fstype in ("tmpfs", "ramfs")
    except Exception:
        return False


def customize_cfg(cfg: DictConfig, save_config=True):
    # multi-processing related
    cfg.system.dask.num_workers = min(cfg.system.dask.num_workers, os.cpu_count())
    if cfg.system.dask.scheduler == "proc":
        cfg.system.dask.scheduler = "processes"
    elif cfg.system.dask.scheduler == "sync":
        cfg.system.dask.scheduler = "synchronous"
    cfg.system.dataloader.num_workers = min(cfg.system.dataloader.num_workers, os.cpu_count())

    # logging related
    cfg.log.root = os.path.abspath(cfg.log.root)
    # data.root is only needed for training; inference-only runs may leave it unset
    if not OmegaConf.is_missing(cfg.data, "root") and cfg.data.root is not None:
        cfg.data.root = os.path.abspath(cfg.data.root)

    if cfg.system.debug:
        cfg.log.project = "debug"
        cfg.log.group = None
        cfg.log.name = None

    if cfg.log.group is None:
        cfg.log.group = HydraConfig.get()["job"]["config_name"]
        if cfg.log.group.startswith("cfg/exp/"):
            cfg.log.group = cfg.log.group[8:]
        if cfg.log.group.endswith(".yaml"):
            cfg.log.group = cfg.log.group[:-5]

    if cfg.log.name is None:
        cfg.log.name = datetime.now().strftime("%y-%m-%d_%H-%M-%S_%f")

    cfg.log.root = str(cfg.log.root)
    cfg.log.project = str(cfg.log.project)
    cfg.log.group = str(cfg.log.group)
    cfg.log.name = str(cfg.log.name)

    exp_id = os.path.join(
        cfg.log.project,
        cfg.log.group,
        cfg.log.name,
    )
    cfg.log.dir = os.path.join(cfg.log.root, "info", exp_id)
    cfg.log.ckpt.dir = os.path.join(cfg.log.root, "ckpt", exp_id)
    cfg.log.temp.dir = os.path.join(cfg.log.root, "temp", exp_id)

    os.makedirs(cfg.log.dir, exist_ok=True)
    os.makedirs(cfg.log.ckpt.dir, exist_ok=True)
    os.makedirs(cfg.log.temp.dir, exist_ok=True)
    if save_config:
        save_cfg(cfg)

    # instantiate temporary directory for logging
    global _temp_dir
    if _temp_dir is None:
        _temp_dir = TemporaryDirectory(dir=cfg.log.temp.dir, ignore_cleanup_errors=True)
    cfg.log.temp.dir = _temp_dir.name

    # Redirect the default temp dir off RAM-backed /tmp. Libraries (HF/diffusers/
    # torch) write multi-GB temp files via the system temp dir during model loading;
    # if that lives on tmpfs it eats the container's memory cgroup limit and OOM-kills
    # the job (orphaned temp files persist across crashes and accumulate). The old
    # check only looked at free space on "/", which never fires when "/" has room but
    # /tmp is tmpfs — so also redirect whenever the system temp dir is RAM-backed.
    total, used, free = shutil.disk_usage("/")
    sys_tmp = tempfile.gettempdir()
    if _is_ram_backed(sys_tmp) or free / (1024**3) < cfg.system.disk_free_gb:
        system_temp_dir = os.path.join(os.path.expanduser("~"), "loco_temp")
        if _is_ram_backed(sys_tmp):
            rich.print(
                f"[yellow]System temp dir {sys_tmp} is RAM-backed (tmpfs); "
                f"redirecting temp files to {system_temp_dir} to avoid OOM.[/yellow]"
            )
        else:
            rich.print(
                f"[red]Warning: Available disk space is less than {cfg.system.disk_free_gb} GB![/red]"
            )
            rich.print(f"Use {system_temp_dir} for temporary files.")
        os.makedirs(system_temp_dir, exist_ok=True)
        tempfile.tempdir = system_temp_dir
        os.environ["TMPDIR"] = tempfile.tempdir

    return cfg


@rank_zero_only
def save_cfg(cfg: DictConfig):
    os.makedirs(cfg.log.dir, exist_ok=True)
    with open(os.path.join("cfg", "__hydra__.yaml"), "r") as f:
        hydra_custom_settings = f.readlines()

    if not os.path.exists(os.path.join(cfg.log.dir, "cfg.yaml")):
        with open(os.path.join(cfg.log.dir, "cfg.yaml"), "w") as f:
            f.writelines(hydra_custom_settings)
            f.write("\n\n")
            OmegaConf.save(config=cfg, f=f, resolve=True)

    if not os.path.exists(os.path.join(cfg.log.dir, "hydra_cfg.yaml")):
        OmegaConf.save(
            config=HydraConfig.get(),
            f=os.path.join(cfg.log.dir, "hydra_cfg.yaml"),
            resolve=True,
        )


def welcome_message(cfg: DictConfig, run: Optional[Run], detailed: bool = False):
    """print welcome message with cfg
    cfg:
        cfg: namespace objects
    """
    if detailed:
        table = Table(title="Config")
        table.add_column("Key", style="cyan")
        table.add_column("Value", style="bright_green")

        for name, age in sorted(cfg.items(), key=lambda k: k[0]):  # type: ignore
            table.add_row(name, str(age))

        console = Console()
        console.print(table)

    rich.print(
        f"Logging: [magenta]{cfg.log.dir}[/magenta]\n"
        f"wandb id: [magenta]{run.id if run is not None else 'offline'}[/magenta]\n"
        f"Machine: [blue]{socket.gethostname()}[/blue]\n"
    )


def finish_message(cfg: DictConfig):
    if _temp_dir is not None:
        _temp_dir.cleanup()

    """print finsih message"""
    rich.print(
        Panel.fit(
            "[bold white]Completed the experiment! :raised_hands:",
            title="Finish",
        )
    )


def seed_everything(seed: int) -> int:
    """Function that sets seed for pseudo-random number generators in: pytorch, numpy, python.random In addition,
    sets the following environment variables:
    Code borrowed from Pytorch Lightning

    Args:
        seed: the integer value seed for global random state in Lightning.
            If `None`, will read seed from `PL_GLOBAL_SEED` env variable
            or select it randomly.
    """
    max_seed_value = np.iinfo(np.uint32).max
    min_seed_value = np.iinfo(np.uint32).min

    if not (min_seed_value <= seed <= max_seed_value):
        rich.print(
            f"{seed} is not in bounds, numpy accepts from {min_seed_value} to {max_seed_value}"
        )
        seed = random.randint(min_seed_value, max_seed_value)

    # so users can verify the seed is properly set in distributed training.
    rich.print(f"Global seed set to {seed}")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    return seed


@rank_zero_only
def copy_codes(path):
    if not os.path.exists(path):
        with open(".gitignore", "r") as f:
            ignore_patterns = [
                line.strip() for line in f.readlines() if line.strip() and not line.startswith("#")
            ]
        gitignore_patterns = [re.compile(fnmatch.translate(p)) for p in ignore_patterns]

        def ignore_func(directory, files):
            ignored = []
            for f in files:
                f_path = os.path.join(directory, f)
                rel_path = os.path.relpath(f_path, start=".")

                for pattern in gitignore_patterns:
                    if pattern.match(rel_path):
                        ignored.append(f)
                        break
            return ignored

        if not os.path.exists(path):
            shutil.copytree(
                ".",
                path,
                ignore=ignore_func,
                symlinks=True,
                dirs_exist_ok=True,
            )


def set_dask_config(cfg):
    if cfg.system.dask.scheduler == "synchronous":
        dask.config.set(scheduler=cfg.system.dask.scheduler)
    elif cfg.system.dask.scheduler == "processes":
        dask.config.set(
            scheduler=cfg.system.dask.scheduler,
            num_workers=cfg.system.dask.num_workers,
            multiprocessing_context=cfg.system.dask.context,
        )
    elif cfg.system.dask.scheduler == "threads":
        dask.config.set(
            scheduler=cfg.system.dask.scheduler,
            num_workers=cfg.system.dask.num_workers,
        )
    else:
        raise ValueError(f"Unknown scheduler: {cfg.system.dask.scheduler}")


@rank_zero_only
def wandb_init(*args, **kwargs) -> Run:
    """Initialize wandb with the given arguments and keyword arguments."""
    return wandb.init(*args, **kwargs)
