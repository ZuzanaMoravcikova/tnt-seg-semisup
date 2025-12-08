# -------------------------------------------------------------
# Author: Zuzana Moravčíková
# Project: Deep-Learning-Based Segmentation of Tunneling Nanotubes in Volumetric Bioimage Data
# Year: 2025
# Contact: 514286@mail.muni.cz
# License: MIT
# -------------------------------------------------------------

import os
import argparse

import torch
import pytorch_lightning as pl

from networks.cs2_net_lightning import CS2Net3DLightning
from dataloaders.tnt_dataset import TNTDataModule
from utils.transforms import bv_test_transform


def build_argparser() -> argparse.ArgumentParser:
    """
    Build and return the argument parser for the testing script.
    """
    p = argparse.ArgumentParser(
        description="UAMT (Mean Teacher) testing with CS2Net backbone"
    )

    # data / sampling
    p.add_argument("--data_path", type=str, required=True)
    p.add_argument("--use_global_stats", type=bool, default=False)
    p.add_argument("--eval_split", type=str, default="test", choices=["train", "test"])
    p.add_argument("--test_quadrant", type=int, default=0)

    # runtime / loader
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--labeled_bs", type=int, default=2)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=13)

    # logging / saving
    p.add_argument("--run_name", type=str, default="rural-violet-12")
    p.add_argument("--args_save_path", type=str, default="args")
    p.add_argument("--ckpt_path",
                   type=str,
                   default="checkpoint_TNTs_cross_val",
                   help="Base folder containing checkpoints")

    # Test-only controls
    p.add_argument(
        "--checkpoint_folder",
        type=str,
        default="val_jaccard",
        help="Subfolder within --ckpt_path to search for the checkpoint "
             "(e.g., val_loss or val_jaccard)."
    )
    p.add_argument("--accelerator", type=str, default="auto")
    p.add_argument("--devices", default="auto", help='Number of devices or "auto"')
    p.add_argument("--save_samples_path", type=str, default="./results/cross_val_pretrained_final")
    p.add_argument("--num_samples_to_save", type=int, default=2)
    p.add_argument("--threshold", type=float, default=0.5, help="Optional binarization threshold.")
    p.add_argument(
        "--voxel_spacing",
        nargs=3,
        type=float,
        default=(9.0, 1.0, 1.0),
        help="Voxel spacing (z, y, x) for Hausdorff distance computations."
    )
    return p


def _resolve_checkpoint(ckpt_root: str, folder: str, run_name: str) -> str:
    """Pick a checkpoint by run_name, or choose the newest in folder if run_name == 'auto'."""
    dirpath = os.path.join(ckpt_root, folder)
    if not os.path.isdir(dirpath):
        raise FileNotFoundError(f"Checkpoint folder not found: {dirpath}")

    if run_name and str(run_name).lower() != "auto":
        ckpt_path = os.path.join(dirpath, f"{run_name}.ckpt")
        if not os.path.isfile(ckpt_path):
            candidates = sorted([f for f in os.listdir(dirpath) if f.endswith(".ckpt")])
            raise FileNotFoundError(
                f"Checkpoint not found: {ckpt_path}\nAvailable: {', '.join(candidates) or '(none)'}"
            )
        return ckpt_path

    candidates = [os.path.join(dirpath, f) for f in os.listdir(dirpath) if f.endswith(".ckpt")]
    if not candidates:
        raise FileNotFoundError(f"No .ckpt files found in {dirpath}")
    newest = max(candidates, key=os.path.getmtime)
    return newest


def main():
    torch.set_float32_matmul_precision("medium")
    args = build_argparser().parse_args()
    pl.seed_everything(args.seed, workers=True)

    # Resolve checkpoint
    ckpt_path = _resolve_checkpoint(args.ckpt_path, args.checkpoint_folder, args.run_name)
    used_run_name = os.path.splitext(os.path.basename(ckpt_path))[0]
    print(f"[info] Using checkpoint: {ckpt_path}")
    print(f"[info] Inferred run name: {used_run_name}")

    # Datamodule initialization
    datamodule = TNTDataModule(
        root_path=args.data_path,
        batch_size=args.batch_size,
        labeled_bs=max(1, args.batch_size // 2),
        num_workers=args.num_workers,
        use_global_stats=bool(args.use_global_stats),
        labeled_random_patches_per_image=0,
        unlabeled_random_crops_per_image=0,
        eval_split="test",
        test_transform=bv_test_transform(),
        seed=args.seed,
        test_quadrant=args.test_quadrant,
    )
    datamodule.setup(stage="test")

    # Trainer
    trainer = pl.Trainer(
        accelerator=args.accelerator,
        devices=args.devices,
        logger=False,
    )

    # Module initialization
    model = CS2Net3DLightning.load_from_checkpoint(
        ckpt_path,
        strict=False,
        save_samples_path=args.save_samples_path,
        num_samples_to_save=args.num_samples_to_save,
        run_name=args.run_name,
        checkpoint_folder=args.checkpoint_folder,
        in_channels=1,
        num_classes=2,
        voxel_spacing=args.voxel_spacing
    )
    trainer.test(model, datamodule=datamodule)


if __name__ == "__main__":
    main()
