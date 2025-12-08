# -------------------------------------------------------------
# Author: Zuzana Moravčíková
# Project: Deep-Learning-Based Segmentation of Tunneling Nanotubes in Volumetric Bioimage Data
# Year: 2025
# Contact: 514286@mail.muni.cz
# License: MIT
# -------------------------------------------------------------

import argparse
import os

import pytorch_lightning as pl
import torch
import wandb
from pytorch_lightning.callbacks import LearningRateMonitor, ModelCheckpoint
from pytorch_lightning.loggers import WandbLogger

from dataloaders.tnt_dataset import TNTDataModule
from networks.cs2_net_lightning import CS2Net3DLightning
from utils.transforms import bv_test_transform, bv_train_transform


def build_argparser() -> argparse.ArgumentParser:
    """
    Build and return the argument parser for the training script.
    """
    p = argparse.ArgumentParser(description="UAMT (Mean Teacher) training with CS2Net backbone")

    p.add_argument("--data_path", type=str, required=True)
    p.add_argument("--padding", nargs=3, type=int, default=(3, 80, 80))
    p.add_argument("--final_size_zyx", nargs=3, type=int, default=(7, 128, 128))
    p.add_argument("--use_global_stats", type=bool, default=False)

    p.add_argument("--labeled_random_patches_per_image", type=int, default=75)
    p.add_argument("--labeled_size_range_z", nargs=2, type=int, default=(6, 8))
    p.add_argument("--labeled_size_range_xy", nargs=2, type=int, default=(90, 128))
    p.add_argument("--min_positive_voxels", type=int, default=300)

    p.add_argument("--unlabeled_random_crops_per_image", type=int, default=10)
    p.add_argument("--unlabeled_size_range_z", nargs=2, type=int, default=(7, 8))
    p.add_argument("--unlabeled_size_range_xy", nargs=2, type=int, default=(90, 128))

    p.add_argument("--eval_split", type=str, default="test", choices=["train", "test"])
    p.add_argument("--test_quadrant", type=int, default=None)

    # train
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--labeled_bs", type=int, default=2)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--seed", type=int, default=13)

    # optim
    p.add_argument("--base_lr", type=float, default=0.0001)
    p.add_argument("--weight_decay", type=float, default=0.00001)
    p.add_argument("--loss_name", type=str, default="cs2NetLoss", choices=["original", "cs2NetLoss"])
    p.add_argument("--cs2_alpha", type=float, default=0.6)
    p.add_argument("--ce_weight", type=float, default=0.5)
    p.add_argument("--dice_weight", type=float, default=0.5)

    p.add_argument("--optimizer_name", type=str, default="adamW", choices=["SGD", "adamW"])
    p.add_argument("--ema_decay", type=float, default=0.99)
    p.add_argument("--consistency_type", type=str, default="mse", choices=["mse", "kl"])
    p.add_argument("--consistency_weight_max", type=float, default=0.1)
    p.add_argument("--consistency_rampup", type=float, default=40.0)
    p.add_argument('--pretrained_ckpt', type=str, default=None, help='Path to a pretrained checkpoint')

    p.add_argument("--project", type=str, default="Semi-supervised2_cross_val")
    p.add_argument("--run_name",
                   type=str,
                   default="auto",
                   help="If 'auto', let W&B assign a random run name; else use the provided name.")
    p.add_argument("--ckpt_path", type=str, default="checkpoint_TNTs_cross_val", help="Base folder for checkpoints")

    return p


def main():
    """
    Entry point for training and evaluation.

    This function:
    - parses command-line arguments,
    - sets global seeds and precision,
    - creates data transforms and the TNTDataModule,
    - instantiates the CS2Net3DLightning model,
    - optionally loads a pretrained checkpoint,
    - initializes W&B logging,
    - configures checkpointing and LR monitoring,
    - runs training and test evaluation via PyTorch Lightning.
    """
    torch.set_float32_matmul_precision("medium")

    args = build_argparser().parse_args()
    pl.seed_everything(args.seed, workers=True)

    train_transform_labeled = bv_train_transform()
    train_transform_unlabeled = bv_train_transform()
    test_transform = bv_test_transform()

    datamodule = TNTDataModule(
        root_path=args.data_path,
        batch_size=args.batch_size,
        labeled_bs=args.labeled_bs,
        num_workers=args.num_workers,
        padding=tuple(args.padding),
        final_size_zyx=tuple(args.final_size_zyx),
        use_global_stats=args.use_global_stats,
        labeled_random_patches_per_image=args.labeled_random_patches_per_image,
        labeled_size_range_z=tuple(args.labeled_size_range_z),
        labeled_size_range_xy=tuple(args.labeled_size_range_xy),
        min_positive_voxels=args.min_positive_voxels,
        unlabeled_random_crops_per_image=args.unlabeled_random_crops_per_image,
        unlabeled_size_range_z=tuple(args.unlabeled_size_range_z),
        unlabeled_size_range_xy=tuple(args.unlabeled_size_range_xy),
        eval_split=args.eval_split,
        train_transform_labeled=train_transform_labeled,
        train_transform_unlabeled=train_transform_unlabeled,
        test_transform=test_transform,
        seed=args.seed,
        test_quadrant=args.test_quadrant,
    )

    model = CS2Net3DLightning(
        in_channels=1,
        num_classes=2,
        base_lr=args.base_lr,
        cs2_loss_alpha=args.cs2_alpha,
        ce_weight=args.ce_weight,
        dice_weight=args.dice_weight,
        weight_decay=args.weight_decay,
        ema_decay=args.ema_decay,
        consistency_type=args.consistency_type,
        consistency_weight_max=args.consistency_weight_max,
        consistency_rampup=args.consistency_rampup,
        labeled_bs=args.labeled_bs,
        patch_size_zyx=tuple(args.final_size_zyx),
        seed=args.seed,
        optimizer_name=args.optimizer_name,
        loss_name=args.loss_name,
    )

    if args.pretrained_ckpt:
        ckpt = torch.load(args.pretrained_ckpt, map_location='cpu')
        model.load_state_dict(ckpt['state_dict'], strict=False)
        print(f"Loaded pretrained weights from {args.pretrained_ckpt}")

    if wandb.run is not None:
        wandb.finish()

    wandb_logger = WandbLogger(
        project=args.project,
        log_model=True,
        name=None if (args.run_name is None or str(args.run_name).lower() == "auto") else args.run_name,
    )
    run = wandb_logger.experiment
    wandb_run_name = run.name or run.id
    print(f"Run name: {wandb_run_name}")

    config_to_log = {
        # dataset
        "data_path": args.root_path,
        "padding": tuple(args.padding),
        "final_zyx": tuple(args.final_size_zyx),
        "use_global_stats": args.use_global_stats,

        # sampling
        "labeled_random_patches_per_image": args.labeled_random_patches_per_image,
        "labeled_size_range_z": tuple(args.labeled_size_range_z),
        "labeled_size_range_xy": tuple(args.labeled_size_range_xy),
        "min_positive_voxels": args.min_positive_voxels,
        "unlabeled_random_crops_per_image": args.unlabeled_random_crops_per_image,
        "unlabeled_size_range_z": tuple(args.unlabeled_size_range_z),
        "unlabeled_size_range_xy": tuple(args.unlabeled_size_range_xy),

        # split
        "eval_split": args.eval_split,

        # training
        "batch_size": args.batch_size,
        "labeled_bs": args.labeled_bs,
        "num_workers": args.num_workers,
        "max_epochs": args.epochs,
        "seed": args.seed,
        'pretrained_ckpt': args.pretrained_ckpt,

        # optimization
        "base_lr": args.base_lr,
        "weight_decay": args.weight_decay,
        "loss_name": args.loss_name,
        "cs2_alpha": args.cs2_alpha,
        "ce_weight": args.ce_weight,
        "dice_weight": args.dice_weight,
        "optimizer_name": args.optimizer_name,
        "ema_decay": args.ema_decay,
        "consistency_type": args.consistency_type,
        "consistency_weight_max": args.consistency_weight_max,
        "consistency_rampup": args.consistency_rampup,

        # bookkeeping
        "project": args.project,
        "ckpt_path": args.ckpt_path,
        "run_name": wandb_run_name,
        "module_class": type(model).__name__,
        "datamodule_class": type(datamodule).__name__,
        "test_quadrant": args.test_quadrant,
        "epochs": args.epochs,
    }
    run.config.update(config_to_log, allow_val_change=True)

    os.makedirs(args.ckpt_path, exist_ok=True)

    checkpoint_loss = ModelCheckpoint(
        dirpath=os.path.join(args.ckpt_path, "val_loss"),
        filename=f"{wandb_run_name}",
        monitor="val loss",
        mode="min",
        save_top_k=1,
    )

    checkpoint_jaccard = ModelCheckpoint(
        dirpath=os.path.join(args.ckpt_path, "val_jaccard"),
        filename=f"{wandb_run_name}",
        monitor="val jaccard",
        mode="max",
        save_top_k=1,
    )

    lr_monitor = LearningRateMonitor(logging_interval="epoch")

    trainer = pl.Trainer(
        max_epochs=args.epochs,
        accelerator="auto",
        devices="auto",
        logger=wandb_logger,
        callbacks=[checkpoint_loss, checkpoint_jaccard, lr_monitor],
        log_every_n_steps=25,
        check_val_every_n_epoch=1,
        precision="32-true",
        gradient_clip_val=0.0,
    )

    trainer.fit(model, datamodule=datamodule)
    trainer.test(model, datamodule=datamodule)

    wandb.finish()


if __name__ == "__main__":
    main()
