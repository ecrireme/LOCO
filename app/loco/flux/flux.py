import os

import torch
import wandb
from lightning.pytorch import Trainer
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.loggers import TensorBoardLogger, WandbLogger
from lightning.pytorch.strategies import DDPStrategy
from lightning.pytorch.utilities.rank_zero import rank_zero_only
from omegaconf import DictConfig
from torch.utils.data import ConcatDataset, DataLoader

from data import DefaultDataLoader

from data.loco.training.anyinsertion import AnyInsertionDataset
from data.loco.training.dreamfuse import DreamFuseDataset
from data.loco.training.fashiontryon import FashionTryonDataset
from data.loco.training.lvis import LVISDataset
from data.loco.training.mose import MoseDataset
from data.loco.training.mvimagenet import MVImageNetDataset
from data.loco.training.openimages import OpenImagesDataset
from data.loco.training.orida import ORIDaDataset
from data.loco.training.sam import SAMDataset
from data.loco.training.test import TestDataset
from data.loco.training.training import DatasetWrapper, custom_collate_fn
from data.loco.training.uvo import UVODataset
from data.loco.training.vipseg import VIPSegDataset
from data.loco.training.vitonhd import VitonHDDataset
from data.loco.training.ytb_vis import YoutubeVISDataset
from data.loco.training.ytb_vos import YoutubeVOSDataset
from data.zarr.training.multiple_dataloaders import ScheduledMultiLoader

from ..loco_v0 import LOCO_V0
from .models.flux import FluxModel


class Flux(LOCO_V0):
    verbose: bool = False

    def __init__(self, cfg: DictConfig) -> None:
        super().__init__(cfg)
        self.use_bfloat16 = cfg.app.use_bfloat16
        self.pretrained_model = cfg.app.pretrained_model

        self.train_batch_size = cfg.app.train_batch_size
        self.val_batch_size = cfg.app.val_batch_size
        self.val_batch_multiplier = cfg.app.val_batch_multiplier

        self.logger_freq = cfg.app.logger_freq
        self.accumulate_grad_batches = cfg.app.accumulate_grad_batches
        self.num_training_steps = cfg.app.num_training_steps
        self.clip_grad_norm = cfg.app.clip_grad_norm

        self.balanced_dataset = getattr(cfg.app, "balanced_dataset", False)

        self.phase = getattr(cfg.app, "phase", "train")

        self.image_size = (512, 512)

        assert not hasattr(self.cfg.app, "mode") or self.cfg.app.mode in [
            "cond_mask_concat",
            "cond_mask_concat_split",
            "hidden_cond_mask_concat",
            "hidden_cond_mask_concat_split",
        ]

    def load_dataset(self) -> None:
        if self.phase != "train":
            return
        if "LOCO" in self.cfg.app.data_list:
            super().load_dataset()

        dataset = {"image": [], "video": [], "tryon": [], "3d": [], "factual": []}

        if "AnyInsertion" in self.cfg.app.data_list:
            dataset["image"].append(
                DatasetWrapper(
                    ConcatDataset(
                        [
                            AnyInsertionDataset(
                                self.cfg,
                                root=os.path.join(
                                    self.cfg.data.AnyInsertion.root, "train/accessory"
                                ),
                                image_size=self.image_size,
                                background_bbox_hole=True,
                            ),
                            AnyInsertionDataset(
                                self.cfg,
                                root=os.path.join(self.cfg.data.AnyInsertion.root, "train/object"),
                                image_size=self.image_size,
                                background_bbox_hole=True,
                            ),
                            AnyInsertionDataset(
                                self.cfg,
                                root=os.path.join(self.cfg.data.AnyInsertion.root, "train/person"),
                                image_size=self.image_size,
                                background_bbox_hole=True,
                            ),
                        ]
                    ),
                    20000 if self.balanced_dataset else None,
                )
            )

        if "DreamFuse" in self.cfg.app.data_list:
            dataset["image"].append(
                DatasetWrapper(
                    DreamFuseDataset(
                        self.cfg,
                        root=self.cfg.data.DreamFuse.root,
                        image_size=self.image_size,
                        background_bbox_hole=False,
                    ),
                    20000 if self.balanced_dataset else None,
                )
            )

        if "ORIDa" in self.cfg.app.data_list:
            dataset["factual"].append(
                DatasetWrapper(
                    ORIDaDataset(
                        self.cfg,
                        root=self.cfg.data.ORIDa.root,
                        image_size=self.image_size,
                        background_bbox_hole=False,
                    ),
                    120000 if self.balanced_dataset else None,
                )
            )

        if "YoutubeVOS" in self.cfg.app.data_list:
            dataset["video"].append(
                DatasetWrapper(
                    YoutubeVOSDataset(
                        self.cfg,
                        root=self.cfg.data.YoutubeVOS.root,
                        image_size=self.image_size,
                        background_bbox_hole=True,
                    ),
                    80000 if self.balanced_dataset else None,
                )
            )

        if "YoutubeVIS" in self.cfg.app.data_list:
            dataset["video"].append(
                DatasetWrapper(
                    YoutubeVISDataset(
                        self.cfg,
                        root=self.cfg.data.YoutubeVIS.root,
                        image_size=self.image_size,
                        background_bbox_hole=True,
                    ),
                    80000 if self.balanced_dataset else None,
                )
            )

        if "SAM" in self.cfg.app.data_list:
            dataset["image"].append(
                DatasetWrapper(
                    SAMDataset(
                        self.cfg,
                        root=self.cfg.data.SAM.root,
                        image_size=self.image_size,
                        background_bbox_hole=True,
                    ),
                    20000 if self.balanced_dataset else None,
                )
            )

        if "LVIS" in self.cfg.app.data_list:
            dataset["image"].append(
                DatasetWrapper(
                    LVISDataset(
                        self.cfg,
                        root=self.cfg.data.LVIS.root,
                        image_size=self.image_size,
                        background_bbox_hole=True,
                    ),
                    20000 if self.balanced_dataset else None,
                )
            )

        if "OpenImages" in self.cfg.app.data_list:
            dataset["image"].append(
                DatasetWrapper(
                    OpenImagesDataset(
                        self.cfg,
                        root=self.cfg.data.OpenImages.root,
                        image_size=self.image_size,
                        background_bbox_hole=True,
                    ),
                    20000 if self.balanced_dataset else None,
                )
            )

        if "VIPSeg" in self.cfg.app.data_list:
            dataset["video"].append(
                DatasetWrapper(
                    VIPSegDataset(
                        self.cfg,
                        root=self.cfg.data.VIPSeg.root,
                        image_size=self.image_size,
                        background_bbox_hole=True,
                    ),
                    60000 if self.balanced_dataset else None,
                )
            )

        if "VitonHD" in self.cfg.app.data_list:
            dataset["tryon"].append(
                DatasetWrapper(
                    VitonHDDataset(
                        self.cfg,
                        root=self.cfg.data.VitonHD.root,
                        image_size=self.image_size,
                        background_bbox_hole=True,
                    ),
                    40000 if self.balanced_dataset else None,
                )
            )

        if "Mose" in self.cfg.app.data_list:
            dataset["video"].append(
                DatasetWrapper(
                    MoseDataset(
                        self.cfg,
                        root=self.cfg.data.Mose.root,
                        image_size=self.image_size,
                        background_bbox_hole=True,
                    ),
                    80000 if self.balanced_dataset else None,
                )
            )

        if "UVO" in self.cfg.app.data_list:
            dataset["video"].append(
                DatasetWrapper(
                    UVODataset(
                        self.cfg,
                        root=self.cfg.data.UVO.root,
                        image_size=self.image_size,
                        background_bbox_hole=True,
                    ),
                    50000 if self.balanced_dataset else None,
                )
            )

        if "MVImageNet" in self.cfg.app.data_list:
            dataset["3d"].append(
                DatasetWrapper(
                    MVImageNetDataset(
                        self.cfg,
                        root=self.cfg.data.MVImageNet.root,
                        image_size=self.image_size,
                        background_bbox_hole=True,
                    ),
                    80000 if self.balanced_dataset else None,
                )
            )

        if "FashionTryon" in self.cfg.app.data_list:
            dataset["tryon"].append(
                DatasetWrapper(
                    FashionTryonDataset(
                        self.cfg,
                        root=self.cfg.data.FashionTryon.root,
                        image_size=self.image_size,
                        background_bbox_hole=True,
                    ),
                    10000 if self.balanced_dataset else None,
                )
            )
        dataset = (
            dataset["image"]
            + dataset["video"]
            + dataset["tryon"]
            + dataset["3d"]
            + dataset["factual"]
        )

        if len(dataset):
            self.dataset_others = ConcatDataset(dataset)
        else:
            self.dataset_others = None

    def load_model(self) -> None:
        print("Loading model...")
        if self.phase != "train" and not self.pretrained_model:
            raise ValueError("app.pretrained_model must point to a trained checkpoint for inference")
        if self.pretrained_model:
            print(f"Loading pretrained model from {self.pretrained_model}...")
            self.model = FluxModel.load_from_checkpoint(
                checkpoint_path=self.pretrained_model,
                map_location="cpu",
                cfg=self.cfg,
                weights_only=False,
            )
        else:
            self.model = FluxModel(self.cfg)
        print("Model loaded.")

        self.symlink_checkpoint()

    @rank_zero_only
    def symlink_checkpoint(self):
        if not os.path.exists(os.path.join(self.cfg.log.dir, "checkpoint")):
            os.symlink(
                os.path.abspath(self.cfg.log.ckpt.dir),
                os.path.join(self.cfg.log.dir, "checkpoint"),
                target_is_directory=True,
            )

    def run(self):
        self.model._loco_data_preprocessor = self.preprocess

        cuda_devices = os.environ.get("CUDA_VISIBLE_DEVICES")
        ngpus = len(cuda_devices.split(",")) if cuda_devices else torch.cuda.device_count()
        # torchrun exports WORLD_SIZE / LOCAL_WORLD_SIZE; a plain single-process launch has neither
        world = int(os.environ.get("WORLD_SIZE", 0))
        local_world = int(os.environ.get("LOCAL_WORLD_SIZE", 0))
        nnodes = max(1, world // local_world) if world and local_world else 1
        precision = "bf16" if self.use_bfloat16 else "16-mixed"
        print(f"ngpus: {ngpus}, nnodes: {nnodes}, precision: {precision}")

        checkpoint_callback = ModelCheckpoint(
            dirpath=self.cfg.log.ckpt.dir,
            every_n_train_steps=self.logger_freq,
            save_on_train_epoch_end=True,
            save_last=True,
            monitor="step",
            save_top_k=5,
            mode="max",
        )

        logger = (
            WandbLogger(experiment=wandb.run, save_dir=self.cfg.log.dir, version="")
            if wandb.run
            else TensorBoardLogger(save_dir=self.cfg.log.dir, version="")
        )

        trainer = Trainer(
            devices=ngpus,
            num_nodes=nnodes,
            strategy=DDPStrategy(find_unused_parameters=False),
            precision=precision,
            accelerator="gpu",
            callbacks=[checkpoint_callback],
            accumulate_grad_batches=self.accumulate_grad_batches,
            logger=logger,
            val_check_interval=self.logger_freq,
            check_val_every_n_epoch=None,
            max_steps=self.num_training_steps,
            gradient_clip_val=self.clip_grad_norm,
            gradient_clip_algorithm="norm",
            # num_sanity_val_steps=0,
            # enable_progress_bar=not self.cfg.system.debug,
        )
        if self.phase == "train":
            dataloader = None
            if "LOCO" in self.cfg.app.data_list:
                dataloader = DefaultDataLoader(
                    self.cfg,
                    dataset=self.dataset,
                    batch_size=self.batch_size,
                    shuffle=True,
                    persistent_workers=True,
                )
            dataloader_others = None
            if self.dataset_others is not None:
                dataloader_others = DefaultDataLoader(
                    self.cfg,
                    dataset=self.dataset_others,
                    batch_size=self.train_batch_size,
                    shuffle=True,
                    persistent_workers=True,
                )
            if dataloader is None and dataloader_others is not None:
                dataloader = dataloader_others
            elif dataloader is not None and dataloader_others is None:
                pass
            elif dataloader is not None and dataloader_others is not None:
                dataloader = DataLoader(
                    ScheduledMultiLoader(
                        [
                            dataloader,
                            dataloader_others,
                        ],
                        self.logger_freq,
                        mode="weighted",
                        probs=self.cfg.app.data_prob,
                    ),
                    batch_size=None,
                )

            val_dataloader = DefaultDataLoader(
                self.cfg,
                dataset=TestDataset(
                    self.cfg,
                    root=None,
                    image_size=self.image_size,
                    background_bbox_hole=self.cfg.data.test_config.background_bbox_hole,
                    ndata=self.val_batch_size * ngpus * nnodes * self.val_batch_multiplier,
                ),
                collate_fn=custom_collate_fn,
                batch_size=self.val_batch_size,
                shuffle=False,
                num_workers=0,
            )

            trainer.fit(
                self.model,
                train_dataloaders=dataloader,
                val_dataloaders=val_dataloader if self.cfg.system.debug is False else None,
                ckpt_path="last",
            )

        else:
            test_dataloader = DefaultDataLoader(
                self.cfg,
                dataset=TestDataset(
                    self.cfg,
                    root=None,
                    image_size=self.image_size,
                    background_bbox_hole=self.cfg.data.test_config.background_bbox_hole,
                ),
                collate_fn=custom_collate_fn,
                batch_size=self.val_batch_size,
                shuffle=False,
                drop_last=False,
                # num_workers=0,
            )
            trainer.test(self.model, dataloaders=test_dataloader)
