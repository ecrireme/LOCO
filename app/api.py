import os
import shutil
from abc import ABCMeta, abstractmethod
from typing import Optional

import dask.array as da
import xarray as xr
from omegaconf import DictConfig
from xarray.backends import ZarrStore
from zarr.codecs import BloscCodec


class AppClass(metaclass=ABCMeta):
    """Base model defining essential APIs"""

    def __init__(self, cfg: DictConfig):
        self.cfg = cfg
        self.device = cfg.system.device
        self.compressor = BloscCodec(cname="zstd", clevel=5, shuffle="shuffle")

    @property
    def global_step(self):
        return self.cfg.global_step

    @global_step.setter
    def global_step(self, iter: int):
        self.cfg.global_step = iter

    def pretty_int(self, x):
        return f"{x:010}"

    def get_training_log_dir(self, version: str = None, make_dir: bool = True):
        if version is None:
            version = self.cfg.app.scene_version
        dir_path = os.path.join(
            self.cfg.log.dir, "training", version, self.pretty_int(self.global_step)
        )
        if make_dir:
            os.makedirs(dir_path, exist_ok=True)
        return dir_path

    def get_checkpoint_dir(
        self, version: str = None, make_dir: bool = True, make_shortcut: bool = True
    ):
        if version is None:
            version = self.cfg.app.scene_version
        dir_path = os.path.join(self.cfg.log.ckpt.dir, version)
        if make_dir:
            os.makedirs(dir_path, exist_ok=True)
        if make_shortcut:
            shortcut = os.path.join(self.get_training_log_dir(), "checkpoints")
            if not os.path.exists(shortcut):
                os.symlink(dir_path, shortcut, target_is_directory=True)
        return dir_path

    def get_input_data_dir(self, version: str = None):
        if version is None:
            version = self.cfg.app.scene_version
        dir_path = os.path.join(self.cfg.data.root, version)
        return dir_path

    def get_result_data_dir(self, version: str = None, make_dir: bool = True):
        if version is None:
            version = self.cfg.app.scene_version
        dir_path = os.path.join(self.cfg.log.dir, "data", version)
        if make_dir:
            os.makedirs(dir_path, exist_ok=True)
        return dir_path

    def get_extra_input_data_dir(self, version: str = None):
        if version is None:
            version = self.cfg.app.scene_version
        dir_path = os.path.join(self.get_input_data_dir(version), "extra_data")
        return dir_path

    def get_extra_result_data_dir(self, version: str = None, make_dir: bool = True):
        if version is None:
            version = self.cfg.app.scene_version
        dir_path = os.path.join(self.get_result_data_dir(version), "extra_data")
        if make_dir:
            os.makedirs(dir_path, exist_ok=True)
        return dir_path

    def get_preview_data_dir(self, version: str = None, make_dir: bool = True):
        if version is None:
            version = self.cfg.app.scene_version
        dir_path = os.path.join(self.cfg.log.dir, "preview", version)
        if make_dir:
            os.makedirs(dir_path, exist_ok=True)
        return dir_path

    def get_temp_data_dir(self, version: str = None, make_dir: bool = True):
        if version is None:
            version = self.cfg.app.scene_version
        dir_path = os.path.join(self.cfg.log.temp.dir, version)
        if make_dir:
            os.makedirs(dir_path, exist_ok=True)
        return dir_path

    @abstractmethod
    def load_dataset(self):
        """Load dataset to run the process."""
        raise NotImplementedError

    @abstractmethod
    def load_model(self):
        """Load checkpoint to resume training, use pre-trained models, or to evaluate models.
        Note that, if checkpoint is not found, this function will init the model."""
        raise NotImplementedError

    @abstractmethod
    def save_model(self, path: Optional[str] = None):
        """Save checkpoint."""
        raise NotImplementedError

    def initialize_zarr(self, result_path: str, info_map: dict, **kwargs) -> ZarrStore:
        return xr.Dataset(
            {
                k: xr.DataArray(
                    da.zeros(v["shape"], dtype=v["dtype"], chunks=v["chunks"]), dims=v["dims"]
                )
                for k, v in info_map.items()
            }
        ).to_zarr(
            result_path,
            mode="w",
            encoding={k: {"compressor": self.compressor} for k in info_map},
            consolidated=True,
            **kwargs,
        )

    def save_zarr(
        self, result_path: str, info_map: dict, data: dict, delete_if_error=False, **kwargs
    ) -> ZarrStore:
        try:
            return xr.Dataset(
                {
                    k: (info_map[k]["dims"], v.rechunk(info_map[k]["chunks"]))
                    for k, v in data.items()
                }
            ).to_zarr(result_path, **kwargs)
        except Exception as e:
            if delete_if_error:
                print(f"Error during saving Zarr: {e}.  Removing incomplete file.")
                shutil.rmtree(result_path)
            raise e

    @abstractmethod
    def run(self):
        """Run the app"""
        raise NotImplementedError
