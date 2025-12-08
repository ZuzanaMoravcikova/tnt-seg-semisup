# -------------------------------------------------------------
# Author: Zuzana Moravčíková
# Project: Deep-Learning-Based Segmentation of Tunneling Nanotubes in Volumetric Bioimage Data
# Year: 2025
# Contact: 514286@mail.muni.cz
# License: MIT
# -------------------------------------------------------------

# code in this file is partially adapted from repository: https://github.com/yulequan/UA-MT

import math
import os
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import pytorch_lightning as pl

from networks.cs2_net import create_model
from utils.losses import (
    softmax_mse_loss,
    softmax_kl_loss,
    CS2NetFromLogits,
    OriginalSupervisedLoss,
)
from utils.ramps import sigmoid_rampup

from torchmetrics.classification import BinaryAccuracy, BinaryPrecision, BinaryRecall
from torchmetrics import JaccardIndex, Specificity
from utils.my_metrics import MedpyHausdorffDistance


class CS2Net3DLightning(pl.LightningModule):
    """
    CS2-Net + UA-MT (Uncertainty-Aware Mean Teacher) for semi-supervised 3D segmentation.

    Training signals
    ----------------
    - Supervised loss on labeled crops:
        * either the original CE+Dice formulation (OriginalSupervisedLoss),
        * or CS2NetFromLogits (cs2-net specific hybrid loss).
    - UA-MT consistency on unlabeled (and optionally labeled) images:
        * Teacher is an EMA of the student.
        * Teacher uses MC-dropout and additive noise (T passes).
        * MC-mean probability p̄ is used as the target.
        * Predictive entropy is used to mask out uncertain voxels.
    """
    def __init__(
            self,
            in_channels: int = 1,
            num_classes: int = 2,
            base_lr: float = 0.01,
            weight_decay: float = 1e-5,
            loss_name: str = "original",
            cs2_loss_alpha: float = 0.6,
            ce_weight: float = 0.5,
            dice_weight: float = 0.5,
            ema_decay: float = 0.99,
            consistency_type: str = "mse",
            optimizer_name: str = "adamW",
            consistency_weight_max: float = 0.1,
            consistency_rampup: float = 40.0,
            labeled_bs: int = 2,
            patch_size_zyx: Tuple[int, int, int] = (7, 128, 128),
            mc_T: int = 8,
            mc_noise_std: float = 0.1,
            seed: int = 1337,
            threshold: float = 0.5,
            voxel_spacing: Tuple[float, float, float] = (9.0, 1.0, 1.0),
            log_to_logger: bool = True,
            num_samples_to_save: int = 0,
            run_name: str | None = None,
            checkpoint_folder: str = "val_loss",
            save_samples_path: str = "./results",
    ) -> None:
        super().__init__()
        self.save_hyperparameters()

        self.student = create_model(ema=False, in_channels=in_channels)
        self.teacher = create_model(ema=True, in_channels=in_channels)
        self.teacher.eval()

        if consistency_type == "mse":
            self.consistency_criterion = softmax_mse_loss
        elif consistency_type == "kl":
            self.consistency_criterion = softmax_kl_loss
        else:
            raise ValueError(f"Unknown consistency_type: {consistency_type}")

        lname = (loss_name or "original").lower()
        if lname in {"cs2netloss", "cs2net"}:
            self.sup_criterion = CS2NetFromLogits(alpha=cs2_loss_alpha)
            self.sup_loss_name = "cs2NetLoss"
        else:
            self.sup_criterion = OriginalSupervisedLoss(
                ce_weight=ce_weight, dice_weight=dice_weight
            )
            self.sup_loss_name = "original"

        torch.manual_seed(seed)

        self._reset_sample_dirs()
        self.saved_samples = 0
        self.test_outputs = []

        th = float(threshold)
        spacing = tuple(voxel_spacing)

        def _build_stage_metrics(spec_average, jacc_average) -> nn.ModuleDict:
            return nn.ModuleDict({
                "accuracy": BinaryAccuracy(threshold=th),
                "sensitivity": BinaryRecall(threshold=th),
                "precision": BinaryPrecision(threshold=th),
                "specificity": Specificity(num_classes=1, threshold=th, average=spec_average, task='binary'),
                "jaccard": JaccardIndex(num_classes=1, threshold=th, average=jacc_average, task='binary'),
                "hausdorff_distance": MedpyHausdorffDistance(percentile=95, threshold=th, spacing=spacing),
            })

        self.metrics = nn.ModuleDict({
            "train_stage": _build_stage_metrics('micro', 'macro'),
            "val_stage": _build_stage_metrics('none', 'macro'),
            "test_stage": _build_stage_metrics('none', 'macro'),
        })

    def _consistency_weight(self, epoch: int) -> float:
        """
        Compute the time-dependent consistency weight.

        Uses the sigmoid ramp-up schedule from *Temporal Ensembling* (Laine & Aila, 2016).
        The weight increases smoothly from 0 to `consistency_weight_max` over the
        first `consistency_rampup` epochs.

        Consistency ramp-up from https://arxiv.org/abs/1610.02242
        """
        return self.hparams.consistency_weight_max * sigmoid_rampup(epoch, self.hparams.consistency_rampup)

    @torch.no_grad()
    def _ema_update(self) -> None:
        """
        Update teacher parameters using exponential moving average (EMA).

        Teacher parameters are updated in-place from the student parameters.
        During early global steps, we adapt `alpha` to approximate a true
        running average.
        """
        alpha = float(self.hparams.ema_decay)
        global_step = max(0, int(self.global_step))
        alpha = min(1.0 - 1.0 / (global_step + 1.0), alpha)
        for ema_p, p in zip(self.teacher.parameters(), self.student.parameters()):
            ema_p.data.mul_(alpha).add_(p.data, alpha=1.0 - alpha)

    @torch.no_grad()
    def _teacher_mc_pass(self, x_u: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Run MC-dropout passes through the teacher on unlabeled inputs.

        Parameters
        ----------
        x_u: Unlabeled input batch `[B, C, Z, Y, X]`.

        Returns
        -------
        prob: MC-mean softmax probabilities, shape `[B, C, Z, Y, X]`.
        entropy: Predictive entropy per voxel, shape `[B, 1, Z, Y, X]`.
        """
        if hasattr(self.teacher, "enable_mc_dropout"):
            self.teacher.enable_mc_dropout(True)
        if hasattr(self.teacher, "freeze_batchnorm_for_mc"):
            self.teacher.freeze_batchnorm_for_mc(True)

        self.teacher.train()

        T = int(self.hparams.mc_T)
        preds = []
        for _ in range(T):
            noise = torch.clamp(torch.randn_like(x_u) * self.hparams.mc_noise_std, -0.2, 0.2)
            logits = self.teacher(x_u + noise)
            preds.append(F.softmax(logits, dim=1))

        if hasattr(self.teacher, "enable_mc_dropout"):
            self.teacher.enable_mc_dropout(False)
        if hasattr(self.teacher, "freeze_batchnorm_for_mc"):
            self.teacher.freeze_batchnorm_for_mc(False)
        self.teacher.eval()

        prob = torch.stack(preds, 0).mean(0)
        entropy = -torch.sum(prob * torch.log(prob + 1e-6), dim=1, keepdim=True)
        return prob, entropy

    def _metrics_from_logits(self, logits: torch.Tensor, y: torch.Tensor, stage: str) -> Dict[str, torch.Tensor]:
        """
        Compute CS2-Net–style metrics using class-1 probability and binary targets.

        Parameters
        ----------
        logits: Raw network outputs `[B, C, Z, Y, X]`.
        y: Integer targets `[B, Z, Y, X]` (0/1 labels).
        stage: One of {"train_stage", "val_stage", "test_stage"}.

        Returns
        -------
        dict: Dictionary with keys: "acc", "sens", "prec", "spec", "jacc", "hd", "hd_95".
        """
        prob1 = F.softmax(logits, dim=1)[:, 1:2]  # [B,1,Z,Y,X]
        target = (y == 1).float().unsqueeze(1)    # [B,1,Z,Y,X]

        m = self.metrics[stage]
        m.to(logits.device)

        acc = m["accuracy"](prob1, target)
        sens = m["sensitivity"](prob1, target)
        prec = m["precision"](prob1, target)
        spec = m["specificity"](prob1, target)
        jacc = m["jaccard"](prob1, target)
        hd, hd_95 = m["hausdorff_distance"](prob1, target)

        return {"acc": acc, "sens": sens,  "prec": prec, "spec": spec, "jacc": jacc, "hd": hd, "hd_95": hd_95}

    def _reset_sample_dirs(self):
        """
        (Re)create result directories for saving samples.

        Uses:
        - `run_name` and `checkpoint_folder` from `hparams` for naming,
        - `save_samples_path` as root folder.

        The resulting structure is:
            <save_samples_path>/<run_name>_<checkpoint_folder>/
                image/
                gt/
                prediction/
        """
        rn = self.hparams.get("run_name", "run")
        cf = self.hparams.get("checkpoint_folder", "val_loss")
        base = self.hparams.get("save_samples_path", "./results")

        self.samples_path = os.path.join(str(base), f"{rn}_{cf}")
        self.image_dir = os.path.join(self.samples_path, "image")
        self.target_dir = os.path.join(self.samples_path, "gt")
        self.pred_dir = os.path.join(self.samples_path, "prediction")

        os.makedirs(self.image_dir, exist_ok=True)
        os.makedirs(self.target_dir, exist_ok=True)
        os.makedirs(self.pred_dir, exist_ok=True)

    def _save_batch_samples(
            self,
            x: torch.Tensor,
            y: torch.Tensor,
            prob: torch.Tensor,
            stage_prefix: str = "train",
            max_to_add: int = 2
    ) -> None:
        """
        Save a few image/target/prediction triplets to disk as `.npy`.

        This helper can be used during training/validation/testing to inspect
        predictions qualitatively.

        Parameters
        ----------
        x: Input images `[B, 1, Z, Y, X]`.
        y: Ground-truth labels `[B, Z, Y, X]` or `[B,1,Z,Y,X]`.
        prob: Probability maps `[B, 1, Z, Y, X]` or `[B, C, Z, Y, X]`.
        stage_prefix: Prefix used in filenames (e.g. "train", "val", "test").
        max_to_add: Maximum number of samples to save from the batch.
        """
        remaining = int(self.hparams.num_samples_to_save) - int(self.saved_samples)
        if remaining <= 0:
            return
        num = min(remaining, int(max_to_add), int(x.shape[0]))
        for i in range(num):
            pred_np = prob[i].squeeze().detach().cpu().numpy()
            image_np = x[i].squeeze().detach().cpu().numpy()
            if y.dim() == 5:
                target_np = y[i].squeeze().detach().cpu().numpy()
            else:
                target_np = (y[i] == 1).squeeze().detach().cpu().numpy().astype(np.uint8)

            sample_id = f"{stage_prefix}_sample_{self.saved_samples}"
            np.save(os.path.join(self.pred_dir,  f"{sample_id}.npy"), pred_np)
            np.save(os.path.join(self.image_dir, f"{sample_id}.npy"), image_np)
            np.save(os.path.join(self.target_dir, f"{sample_id}.npy"), target_np)
            print(f"saved to {self.pred_dir}, {self.image_dir}, {self.target_dir}")
            self.saved_samples += 1

    def configure_optimizers(self) -> Dict:
        """Select optimizer and schedule (cosine over epochs)."""
        name = self.hparams.optimizer_name
        if name == "SGD":
            opt = torch.optim.SGD(self.student.parameters(),
                                  lr=self.hparams.base_lr,
                                  momentum=0.9,
                                  weight_decay=self.hparams.weight_decay)
        elif name == "adamW":
            opt = torch.optim.AdamW(self.student.parameters(),
                                    lr=self.hparams.base_lr,
                                    weight_decay=self.hparams.weight_decay)
        else:
            raise ValueError(f"Unknown optimizer: {name}")

        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=self.trainer.max_epochs or 1, eta_min=1e-6)
        return {"optimizer": opt, "lr_scheduler": {"scheduler": sched, "interval": "step"}}

    def log_metrics(
            self,
            loss=None, acc=None, sens=None, prec=None, spec=None, jacc=None, hd=None, hd_95=None,
            prefix: str = "train",
            on_epoch: bool = True,
            on_step: bool = False,
            prog_bar_keys=(),
    ):
        """logging helper """
        def _log_one(metric_name: str, value):
            if value is None:
                return
            use_prog_bar = (metric_name in prog_bar_keys)
            self.log(f"{prefix} {metric_name}", value, on_epoch=on_epoch, on_step=on_step, prog_bar=use_prog_bar)

        _log_one("loss", loss)
        _log_one("acc", acc)
        _log_one("sensitivity", sens)
        _log_one("precision", prec)
        _log_one("specificity", spec)
        _log_one("jaccard", jacc)
        _log_one("hausdorff distance", hd)
        _log_one("hausdorff distance 95", hd_95)

    def on_fit_start(self) -> None:
        self._reset_sample_dirs()

    def on_test_start(self):
        self.saved_samples = 0
        self._reset_sample_dirs()

    def training_step(self, batch: Dict[str, torch.Tensor], batch_idx: int) -> torch.Tensor:
        """
        One training iteration with UA-MT:
            - Supervised loss on labeled slice.
            - Consistency loss on unlabeled slice, masked by teacher uncertainty.
            - EMA teacher update after the optimizer step.
        """
        x = batch["image"]
        y = batch["label"]
        B = x.shape[0]
        lb = int(self.hparams.labeled_bs)
        xu = x[lb:] if B > lb else x[:0]

        # Forward student
        logits = self.student(x)

        # Supervised loss (labeled portion)
        sup_loss = torch.tensor(0.0, device=self.device)
        train_metrics = {}
        if lb > 0:
            y_l = y[:lb]
            sup_loss = self.sup_criterion(logits[:lb], y_l)
            train_metrics = self._metrics_from_logits(logits[:lb], y_l, stage="train_stage")

        # Consistency loss with uncertainty mask (unlabeled portion)
        cons_loss = torch.tensor(0.0, device=self.device)
        mask_ratio = torch.tensor(0.0, device=self.device)
        if xu.numel() > 0:
            with torch.no_grad():
                prob_t, entropy = self._teacher_mc_pass(xu)
            th = (0.75 + 0.25 * sigmoid_rampup(self.current_epoch, self.hparams.consistency_rampup)) * math.log(2.0)
            mask = (entropy < th).float()
            mask_ratio = mask.mean()

            target_logits = torch.log(prob_t.clamp_min(1e-6))
            cons_dist_full = self.consistency_criterion(logits[lb:], target_logits)
            C = float(logits.shape[1])
            cons_dist = (mask * cons_dist_full).sum() / (C * mask.sum().clamp_min(1.0))
            cons_loss = self._consistency_weight(self.current_epoch) * cons_dist

        loss = sup_loss + cons_loss

        self.log("train sup_loss", sup_loss, on_step=True)
        self.log("train cons_loss", cons_loss, on_step=True)
        self.log("train mask_ratio", mask_ratio, on_step=True)

        # csnet-style train metrics
        if train_metrics and self.hparams.log_to_logger:
            self.log_metrics(
                loss=loss,
                acc=train_metrics["acc"],
                sens=train_metrics["sens"],
                prec=train_metrics["prec"],
                spec=train_metrics["spec"],
                jacc=train_metrics["jacc"],
                hd=train_metrics.get("hd"),
                hd_95=train_metrics.get("hd_95"),
                prefix="train",
                on_epoch=False,  # like your csnet_3d_tnts training
                on_step=True,
            )
        return loss

    def on_train_batch_end(self, outputs, batch, batch_idx: int) -> None:
        self._ema_update()

    def validation_step(self, batch: Dict[str, torch.Tensor], batch_idx: int):
        x = batch["image"]
        y = batch["label"]
        logits = self.student(x)

        sup = self.sup_criterion(logits, y)
        m = self._metrics_from_logits(logits, y, stage="val_stage")
        self.log_metrics(
            loss=sup,
            acc=m["acc"],
            sens=m["sens"],
            prec=m["prec"],
            spec=m["spec"],
            jacc=m["jacc"],
            hd=m.get("hd"),
            hd_95=m.get("hd_95"),
            prefix="val",
            on_epoch=True,
            on_step=False,
        )

        return {"val/loss": sup}

    def test_step(self, batch: Dict[str, torch.Tensor], batch_idx: int):
        x = batch["image"]
        y = batch["label"]
        logits = self.student(x)
        prob = F.softmax(logits, dim=1)

        sup = self.sup_criterion(logits, y)

        m = self._metrics_from_logits(logits, y, stage="test_stage")
        if self.hparams.log_to_logger:
            self.log_metrics(
                loss=sup,
                acc=m["acc"],
                sens=m["sens"],
                prec=m["prec"],
                spec=m["spec"],
                jacc=m["jacc"],
                hd=m.get("hd"),
                hd_95=m.get("hd_95"),
                prefix="test",
                on_epoch=True,
                on_step=False,
            )

        if self.saved_samples < int(self.hparams.num_samples_to_save):
            B = x.shape[0]
            num_to_save = min(int(self.hparams.num_samples_to_save) - self.saved_samples, B)
            prob1 = prob[:, 1]
            for i in range(num_to_save):
                pred_np = prob1[i].detach().cpu().numpy()
                image_np = x[i].squeeze(0).detach().cpu().numpy()
                if y.dim() == 5:
                    target_np = y[i].squeeze(0).detach().cpu().numpy()
                else:
                    target_np = (y[i] == 1).detach().cpu().numpy().astype(np.uint8)

                sample_id = f"sample_{self.saved_samples + i}"
                np.save(os.path.join(self.pred_dir, f"{sample_id}.npy"), pred_np)
                np.save(os.path.join(self.image_dir, f"{sample_id}.npy"), image_np)
                np.save(os.path.join(self.target_dir, f"{sample_id}.npy"), target_np)
            self.saved_samples += num_to_save

        self.test_outputs.append({
            "loss": sup.detach(),
            "acc": m["acc"].detach(),
            "sens": m["sens"].detach(),
            "prec": m["prec"].detach(),
            "spec": m["spec"].detach(),
            "jacc": m["jacc"].detach(),
            "hd": m["hd"].detach(),
            "hd_95": m["hd_95"].detach(),
        })
        return sup

    def on_test_epoch_end(self) -> None:
        if not self.test_outputs:
            return

        def _stack_and_stats(tensors):
            """Aggregate simple stats across test batches (mean/var) for a quick summary."""
            t = torch.stack(tensors)
            return t.mean().item(), t.var(unbiased=False).item()

        losses = [o["loss"] for o in self.test_outputs]
        accs = [o["acc"] for o in self.test_outputs]
        senss = [o["sens"] for o in self.test_outputs]
        precs = [o["prec"] for o in self.test_outputs]
        specs = [o["spec"] for o in self.test_outputs]
        jaccs = [o["jacc"] for o in self.test_outputs]
        hd = [o["hd"] for o in self.test_outputs]
        hd95 = [o["hd_95"] for o in self.test_outputs]

        mean_loss, var_loss = _stack_and_stats(losses)
        mean_acc,  var_acc = _stack_and_stats(accs)
        mean_sens, var_sens = _stack_and_stats(senss)
        mean_prec, var_prec = _stack_and_stats(precs)
        mean_spec, var_spec = _stack_and_stats(specs)
        mean_jacc, var_jacc = _stack_and_stats(jaccs)
        mean_hd, var_hd = _stack_and_stats(hd)
        mean_hd95, var_hd95 = _stack_and_stats(hd95)

        print("--------------------------------------------------------------------")
        print("RESULTS")
        print(f"    Loss           = {mean_loss:.3f}")
        print(f"    Accuracy       = {100 * mean_acc:.1f}%")
        print(f"    Sensitivity    = {100 * mean_sens:.1f}%")
        print(f"    Precision      = {100 * mean_prec:.1f}%")
        print(f"    Specificity    = {100 * mean_spec:.1f}%")
        print(f"    Jaccard        = {100 * mean_jacc:.1f}%")
        print(f"    HD             = {mean_hd:.1f} voxels")
        print(f"    95HD           = {mean_hd95:.1f} voxels")
        print("--------------------------------------------------------------------")
