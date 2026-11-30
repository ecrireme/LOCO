from functools import partial

import dask
import torch.multiprocessing as mp
from torch.utils.data import DataLoader

from utils.manager import set_dask_config

# from app.depth.estimate.gaussian_splatting.models import gaussian_model, render


def worker_init_fn(worker_id, cfg):
    # render.dgr.compile_rasterizer(worker_id)
    # gaussian_model.simpleknn.compile_simpleknn(worker_id)
    # print(f"Worker {worker_id} using dask scheduler: {cfg.system.dask.scheduler}")
    if cfg.system.dask.scheduler == "processes":
        # Pytorch Dataloader spawns new processes as daemon, which makes dask scheduler to use threads in each workers
        # Only main process may use dask multi-process scheduler
        dask.config.set(num_workers=cfg.system.dask.num_workers)
    else:
        set_dask_config(cfg)


class DefaultDataLoader(DataLoader):
    def __init__(self, cfg, *args, **kwargs):
        self.cfg = cfg
        if "batch_size" not in kwargs:
            kwargs["batch_size"] = 1
        if "shuffle" not in kwargs:
            kwargs["shuffle"] = False
        if "drop_last" not in kwargs:
            kwargs["drop_last"] = False
        if "num_workers" not in kwargs:
            kwargs["num_workers"] = cfg.system.dataloader.num_workers
        if "multiprocessing_context" not in kwargs:
            kwargs["multiprocessing_context"] = mp.get_context(cfg.system.dataloader.context)
        if "prefetch_factor" not in kwargs:
            kwargs["prefetch_factor"] = cfg.system.dataloader.prefetch_factor
        if "worker_init_fn" not in kwargs:
            kwargs["worker_init_fn"] = partial(worker_init_fn, cfg=cfg)

        if kwargs["num_workers"] == 0:
            kwargs["multiprocessing_context"] = None
            kwargs["prefetch_factor"] = None
            kwargs["worker_init_fn"] = None
            if "persistent_workers" in kwargs:
                del kwargs["persistent_workers"]

        super().__init__(*args, **kwargs)
