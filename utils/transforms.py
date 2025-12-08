# -------------------------------------------------------------
# Author: Zuzana Moravčíková
# Project: Deep-Learning-Based Segmentation of Tunneling Nanotubes in Volumetric Bioimage Data
# Year: 2025
# Contact: 514286@mail.muni.cz
# License: MIT
# -------------------------------------------------------------

from typing import Tuple
import bio_volumentations as bv
import numpy as np
import torch


class CenterCropToDivisible(bv.DualTransform):
    """
    Custom Bio-Volumentations transform:
    Crops image + mask to the largest center crop where height and width are divisible by divisor.
    """
    def __init__(self, divisor=16, always_apply=True, p=1.0):
        super().__init__(always_apply=always_apply, p=p)
        self.divisor = divisor

    def apply(self, img, **params):
        if img.ndim == 3:
            img = img[np.newaxis, ...]  # Add channel dimension if missing
        elif img.ndim != 4:
            raise ValueError(f"Expected 3D or 4D image, got {img.ndim}D")
        _, z, h, w = img.shape
        new_h = (h // self.divisor) * self.divisor
        new_w = (w // self.divisor) * self.divisor
        top = (h - new_h) // 2
        left = (w - new_w) // 2
        return img[:, :, top:top + new_h, left:left + new_w]


class CenterCropPixels(bv.DualTransform):
    """
    Crop exactly `h_crop` pixels from the Y-axis (height) and `w_crop` pixels
    from the X-axis (width), equally from both sides, so that the remaining
    region stays centred.  Works for 2-D, 3-D, 4-D or 5-D images where the
    last two axes are (Y, X).

    Parameters
    ----------
    h_crop : int
        Total number of pixels to remove along the height (Y) dimension.
    w_crop : int
        Total number of pixels to remove along the width (X) dimension.
    always_apply : bool, default False
        If True, the transform is always executed inside Compose.
    p : float, default 1.0
        Probability of applying the transform (kept at 1 by default because
        this is a deterministic crop).
    """
    def __init__(self, h_crop: int, w_crop: int,
                 always_apply: bool = False, p: float = 1.0):
        super().__init__(always_apply, p)

        if h_crop < 0 or w_crop < 0:
            raise ValueError("h_crop and w_crop must be non-negative.")
        self.h_crop = h_crop
        self.w_crop = w_crop

    def apply(self, arr: np.ndarray, **params):
        h_total, w_total = self.h_crop, self.w_crop
        top = h_total // 2
        bottom = h_total - top  # handle odd numbers gracefully
        left = w_total // 2
        right = w_total - left

        if arr.shape[-2] <= h_total or arr.shape[-1] <= w_total:
            raise ValueError(
                f"Requested crop ({h_total}, {w_total}) "
                f"is larger than the input size {arr.shape[-2:]}"
            )

        slices = [slice(None)] * arr.ndim
        slices[-2] = slice(top, arr.shape[-2] - bottom)
        slices[-1] = slice(left, arr.shape[-1] - right)
        return arr[tuple(slices)]


def bv_train_transform():
    return bv.Compose([
        # ---------- Intensity Transformations ----------
        bv.RandomGamma(gamma_limit=(0.8, 1.2), p=0.6),
        bv.GaussianBlur(sigma=0.5, p=0.3),
        bv.RandomFlip(axes_to_choose=[1, 2, 3], p=0.5),
        bv.RandomRotate90(axes=[1], p=0.5),
        bv.RandomAffineTransform(
            angle_limit=(-30, 30, 0, 0, 0, 0),
            border_mode='constant',
            ival=0.0,
            mval=0.0,
            p=0.6
        ),
    ])


def bv_test_transform():
    return bv.Compose([
    ])


def center_crop_or_pad_after_transform(arr: np.ndarray | torch.Tensor,
                                       out_zyx: Tuple[int, int, int],
                                       is_mask: bool = False):
    """
    Center-pad and/or center-crop to exactly out_zyx on (Z,Y,X).
    Supports np.ndarray or torch.Tensor of shape (Z,Y,X) or (1,Z,Y,X).
    """
    is_tensor = torch.is_tensor(arr)
    A = arr
    squeeze_c = False

    if A.ndim == 3:
        A = A[None, ...]  # -> (1,Z,Y,X)
        squeeze_c = True
    elif A.ndim != 4:
        raise ValueError(f"Expected 3D or 4D array/tensor, got shape {A.shape}")

    _, Z, Y, X = A.shape
    OZ, OY, OX = out_zyx

    pad_z = max(0, OZ - Z)
    pad_y = max(0, OY - Y)
    pad_x = max(0, OX - X)

    if pad_z or pad_y or pad_x:
        pz0, pz1 = pad_z // 2, pad_z - pad_z // 2
        py0, py1 = pad_y // 2, pad_y - pad_y // 2
        px0, px1 = pad_x // 2, pad_x - pad_x // 2
        if is_tensor:
            import torch.nn.functional as _F
            A = _F.pad(A, (px0, px1, py0, py1, pz0, pz1), value=0)
        else:
            A = np.pad(A, ((0, 0), (pz0, pz1), (py0, py1), (px0, px1)),
                        mode="constant", constant_values=0)

    _, Z, Y, X = A.shape
    z0 = max(0, (Z - OZ) // 2)
    y0 = max(0, (Y - OY) // 2)
    x0 = max(0, (X - OX) // 2)
    A = A[:, z0:z0 + OZ, y0:y0 + OY, x0:x0 + OX]

    if squeeze_c:
        A = A[0]
    return A
