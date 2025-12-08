# -------------------------------------------------------------
# Author: Zuzana Moravčíková
# Project: Deep-Learning-Based Segmentation of Tunneling Nanotubes in Volumetric Bioimage Data
# Year: 2025
# Contact: 514286@mail.muni.cz
# License: MIT
# -------------------------------------------------------------

import os
import random
import itertools
from typing import List, Tuple, Optional, Sequence

import numpy as np
from skimage import io
from skimage.measure import label, regionprops

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.utils.data.sampler import Sampler
import pytorch_lightning as pl

from utils.transforms import center_crop_or_pad_after_transform


def scan_tnt_pairs(
        root_dir: str,
        images_subdir: str = '01',
        masks_subdir: str = '01_GT/SEG'
    ) -> Tuple[List[str], List[Optional[str]]]:
    """
    Return aligned lists of image paths and *optional* mask paths.
    """
    images_dir = os.path.join(root_dir, images_subdir)
    masks_dir = os.path.join(root_dir, masks_subdir)

    image_paths = sorted([os.path.join(images_dir, f) for f in os.listdir(images_dir) if f.endswith('.tif')])
    mask_paths: List[Optional[str]] = []

    for img_path in image_paths:
        name = os.path.basename(img_path)
        cur_id = name[1:4]
        cand = os.path.join(masks_dir, f'mask{cur_id}.tif')
        mask_paths.append(cand if os.path.exists(cand) else None)

    return image_paths, mask_paths


def compute_global_min_max(paths: List[str]) -> Tuple[float, float]:
    """Compute dataset-wide min/max for intensity normalization."""
    gmin, gmax = float('inf'), float('-inf')
    for p in paths:
        v = io.imread(p).astype(np.float32)
        gmin = min(gmin, float(v.min()))
        gmax = max(gmax, float(v.max()))
    if not np.isfinite(gmin) or not np.isfinite(gmax) or gmax <= gmin:
        gmin, gmax = 0.0, 1.0
    return gmin, gmax


def load_volume(
        path: str,
        dtype=np.float32,
        normalize: bool = True,
        use_global: bool = True,
        gmin: Optional[float] = None,
        gmax: Optional[float] = None
    ) -> np.ndarray:
    """Load a 3D tiff and optionally normalize to [0,1]."""
    vol = io.imread(path).astype(dtype)
    if normalize:
        if use_global and gmin is not None and gmax is not None and gmax > gmin:
            vol = (vol - gmin) / (gmax - gmin)
        else:
            vmin, vmax = vol.min(), vol.max()
            if vmax > vmin:
                vol = (vol - vmin) / (vmax - vmin)
            else:
                vol = vol * 0.0
    return vol


def suggest_square(idx: int) -> dict:
    """
    Map 0..3 to fixed 256x256 rectangles within a 512x512 XY plane.
    Returns dict with 'left','right','top','bottom' indices (inclusive bounds).
    """
    assert 0 <= idx <= 3
    if idx == 0:
        return {'left': 0, 'right': 255, 'top': 0, 'bottom': 255}
    elif idx == 1:
        return {'left': 256, 'right': 511, 'top': 0, 'bottom': 256}
    elif idx == 2:
        return {'left': 0, 'right': 255, 'top': 256, 'bottom': 511}
    else:
        return {'left': 256, 'right': 511, 'top': 256, 'bottom': 511}


def suggest_validation_coords(
    x_size: int,
    y_size: int,
    masked_part: int,
    img_width: int = 512,
    img_height: int = 512,
) -> dict:
    """
    Pick a validation rectangle of size (x_size, y_size) that does not
    overlap with the masked quadrant (masked_part).
    Mirrors the logic used in the fully supervised TNTDatasetMasked.
    """
    forbidden = suggest_square(masked_part)

    if x_size > img_width or y_size > img_height:
        raise ValueError("Validation window larger than image.")

    def overlaps(a: dict, b: dict) -> bool:
        return not (
            a["right"] < b["left"]
            or a["left"] > b["right"]
            or a["bottom"] < b["top"]
            or a["top"] > b["bottom"]
        )

    for top in range(0, img_height - y_size + 1):
        for left in range(0, img_width - x_size + 1):
            cand = {
                "left": left,
                "right": left + x_size - 1,
                "top": top,
                "bottom": top + y_size - 1,
            }
            if not overlaps(cand, forbidden):
                return cand
    return {"left": 0, "right": x_size - 1, "top": 0, "bottom": y_size - 1}


def expand_rectangle(
    rect: dict,
    margin_xy: int | Tuple[int, int],
    max_y: int,
    max_x: int,
    ) -> dict:
    """
    Expand rectangle in y/x by margin, clipped to image bounds.
    """
    if isinstance(margin_xy, int):
        my = mx = margin_xy
    else:
        my, mx = margin_xy

    top = max(0, rect["top"] - my)
    bottom = min(max_y - 1, rect["bottom"] + my)
    left = max(0, rect["left"] - mx)
    right = min(max_x - 1, rect["right"] + mx)

    return {"top": top, "bottom": bottom, "left": left, "right": right}


def mask_rect(
        images: Sequence[np.ndarray],
        masks: Optional[Sequence[Optional[np.ndarray]]] = None,
        top: int = 0, bottom: int = 229, left: int = 0, right: int = 229,
        split: str = "train",
    ):
    """
    Apply rectangular masking to images (and masks if provided).

    - If masks is None: return masked images only (list of np.ndarray).
    - If masks is a list (some entries may be None):
        * For labeled entries (mask present): mask image & mask.
        * For unlabeled entries (mask None): mask image only; keep None aligned.
      Returns a tuple: (out_images, out_masks).

    split:
      - 'train' → zero the rectangle (hide it)
      - 'test'  → keep ONLY the rectangle (zero everything else)
    """
    if split not in ("train", "test"):
        raise ValueError("split must be 'train' or 'test'")

    rect = (slice(None), slice(top, bottom + 1), slice(left, right + 1))

    def mask_one(arr: np.ndarray) -> np.ndarray:
        """Apply rectangle masking to a single array according to `split`."""
        if split == "train":
            out = arr.copy()
            out[rect] = 0
            return out
        else:
            out = np.zeros_like(arr)
            out[rect] = arr[rect]
            return out

    if masks is None:
        return [mask_one(img) for img in images]

    out_images: List[np.ndarray] = []
    out_masks: List[Optional[np.ndarray]] = []

    for img, msk in zip(images, masks):
        if msk is None:
            out_images.append(mask_one(img))
            out_masks.append(None)
        else:
            if img.shape != msk.shape:
                raise ValueError(f"Image/Mask shape mismatch: {img.shape} vs {msk.shape}")
            out_images.append(mask_one(img))
            out_masks.append(mask_one(msk))

    return out_images, out_masks


def extract_structure_crops(
        image: np.ndarray,
        mask: np.ndarray,
        padding: Tuple[int, int, int] = (2, 50, 50),
        z_policy: str = "full",
        fixed_z: Optional[int] = None
    ) -> List[Tuple[np.ndarray, np.ndarray]]:
    """
    Extracts 3D crops around labeled regions in the mask.
    z_policy:
      - "full": take all Z slices (0..sz) for every crop
      - "pad":  use original padding-based Z (old behavior)
      - "fixed": take exactly `fixed_z` slices centered on the object (clamped to bounds)
    """
    assert image.shape == mask.shape
    crops = []
    labeled_mask = label(mask)
    regions = regionprops(labeled_mask)
    pz, py, px = padding
    sz, sy, sx = mask.shape

    for region in regions:
        minz, miny, minx, maxz, maxy, maxx = region.bbox

        if z_policy == "full":
            z0, z1 = 0, sz
        elif z_policy == "fixed":
            L = min(fixed_z if fixed_z is not None else sz, sz)
            cz = (minz + maxz - 1) // 2
            z0 = max(0, min(cz - L // 2, sz - L))
            z1 = z0 + L
        else:  # "pad"
            z0 = max(minz - pz, 0)
            z1 = min(maxz + pz, sz)

        y0 = max(miny - py, 0)
        y1 = min(maxy + py, sy)
        x0 = max(minx - px, 0)
        x1 = min(maxx + px, sx)

        image_crop = image[z0:z1, y0:y1, x0:x1]
        mask_crop = (labeled_mask[z0:z1, y0:y1, x0:x1] > 0).astype(np.uint8)
        crops.append((image_crop, mask_crop))

    return crops


def extract_all_crops(
        images: Sequence[np.ndarray],
        masks: Sequence[np.ndarray],
        padding: Tuple[int, int, int] = (2, 50, 50)
    ) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Apply `extract_structure_crops` to all images and concatenate the results."""
    all_crops: List[Tuple[np.ndarray, np.ndarray]] = []
    for img, msk in zip(images, masks):
        all_crops.extend(extract_structure_crops(img, msk, padding))
    return all_crops


def sample_random_patches(
        image: np.ndarray,
        mask: Optional[np.ndarray],
        num_patches: int = 5,
        size_range_z: Tuple[int, int] = (3, 7),
        size_range_xy: Tuple[int, int] = (64, 256),
        min_positive_voxels: int = 10,
        max_attempts: int = 50,
        rng: random.Random = random
    ) -> List[Tuple[np.ndarray, Optional[np.ndarray]]]:
    """
    Random 3-D crops. If a mask is provided, enforce >= min_positive_voxels.
    If no valid patch after `max_attempts`, skip that slot.
    """
    z, y, x = image.shape
    zi_min, zi_max = size_range_z
    xy_min, xy_max = size_range_xy
    patches = []

    for _ in range(num_patches):
        attempts = 0
        while attempts < max_attempts:
            dz = rng.randint(zi_min, min(zi_max, z))
            dy = rng.randint(xy_min, min(xy_max, y))
            dx = rng.randint(xy_min, min(xy_max, x))

            z0 = rng.randint(0, z - dz)
            y0 = rng.randint(0, y - dy)
            x0 = rng.randint(0, x - dx)
            z1, y1, x1 = z0 + dz, y0 + dy, x0 + dx

            imgc = image[z0:z1, y0:y1, x0:x1]
            if mask is None:
                patches.append((imgc, None))
                break
            else:
                m = (mask[z0:z1, y0:y1, x0:x1] > 0).astype(np.uint8)
                if m.sum() >= min_positive_voxels:
                    patches.append((imgc, m))
                    break
            attempts += 1

    return patches


def crop_zeros(
        image: np.ndarray,
        mask: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
    """Crop both image and mask to the bounding box of non-zero *image* voxels."""
    assert image.shape == mask.shape and image.ndim == 3
    nz = np.argwhere(image != 0)

    if nz.size == 0:
        return image, mask

    z0, y0, x0 = nz.min(axis=0)
    z1, y1, x1 = nz.max(axis=0) + 1

    return image[z0:z1, y0:y1, x0:x1], mask[z0:z1, y0:y1, x0:x1]


def crops_zeros_all(
        images: Sequence[np.ndarray],
        masks: Sequence[np.ndarray]
    ) -> List[Tuple[np.ndarray, np.ndarray]]:
    return [crop_zeros(img, msk) for img, msk in zip(images, masks)]


class SemiSupervisedTNTDataset(Dataset):
    def __init__(
            self,
            root_dir: str,
            split: str = "train",
            images_subdir: str = "01",
            masks_subdir: str = "01_GT/SEG",
            padding: Tuple[int, int, int] = (3, 80, 80),
            transform_labeled=None,
            transform_unlabeled=None,
            use_global_stats: bool = True,
            instance_seg: bool = False,
            labeled_random_patches_per_image: int = 0,
            labeled_size_range_z: Tuple[int, int] = (3, 7),
            labeled_size_range_xy: Tuple[int, int] = (90, 128),
            min_positive_voxels: int = 10,
            unlabeled_random_crops_per_image: int = 10,
            unlabeled_size_range_z: Tuple[int, int] = (3, 7),
            unlabeled_size_range_xy: Tuple[int, int] = (90, 128),
            rng_seed: int = 13,
            return_flag: bool = True,
            final_size_zyx: Optional[Tuple[int, int, int]] = None,
            indices: Optional[Sequence[int]] = None,
            test_quadrant: Optional[int] = None,
            test_context_margin_xy: int | Tuple[int, int] = 0,
            validation_size: Optional[Tuple[int, int]] = (128, 128),
    ) -> None:
        """
        Semi-supervised TNT dataset with quadrant-based geofencing.

        Splits:
          - 'train':
              * Test quadrant and validation rectangle are zeroed out (masked).
              * Labeled crops are structure-based + optional random positive patches.
              * Unlabeled crops are random patches from unlabeled volumes.
          - 'val':
              * Uses a dedicated validation rectangle in XY, non-overlapping
                with the test quadrant.
              * Only labeled data is used; unlabeled ignored.
          - 'test':
              * Uses the test quadrant with an additional XY context margin,
                following the fully supervised TNTDatasetMasked logic.
              * Only labeled data is used.

        The dataset outputs (image, mask, flag), where:
          - image: 4D array [1, Z, Y, X],
          - mask:  3D array [Z, Y, X] (int32),
          - flag:  1 for supervised (labeled) items, 0 for unlabeled.

        Parameters
        ----------
        root_dir: Root directory of TNT dataset.
        split: One of {"train", "val", "test"}.
        images_subdir, masks_subdir: Subdirectories for images and masks.
        padding: Padding (Z, Y, X) for bounding-box based structure crops.
        transform_labeled: Augmentation/transform applied to labeled samples.
        transform_unlabeled: Augmentation/transform applied to unlabeled samples.
        use_global_stats: Whether to normalize using global statistics.
        instance_seg: If False, mask is binarized; if True, instance labels are kept.
        labeled_random_patches_per_image: How many additional random positive patches per labeled image.
        labeled_size_range_z, labeled_size_range_xy: Size ranges for labeled random patches.
        min_positive_voxels: Minimum positive voxels required in labeled random patches.
        unlabeled_random_crops_per_image: Number of random patches per unlabeled image.
        unlabeled_size_range_z, unlabeled_size_range_xy: Size ranges for unlabeled patches.
        rng_seed: Seed for internal RNG used in patch sampling.
        return_flag: Whether __getitem__ returns (image, mask, flag) or only (image, mask).
        final_size_zyx: Final (Z, Y, X) size for center cropping/padding after transforms.
        indices: Optional subset of labeled crops to keep (index list).
        test_quadrant: Quadrant index (0..3) held out for testing.
        test_context_margin_xy: XY context margin added around the test quadrant at test time.
        validation_size: Size (H, W) of the validation rectangle in XY.
        """
        super().__init__()
        assert split in {"train", "val", "test"}, f"Unknown split: {split}"

        self.root_dir = root_dir
        self.split = split
        self.images_subdir = images_subdir
        self.masks_subdir = masks_subdir
        self.padding = padding
        self.transform_labeled = transform_labeled
        self.transform_unlabeled = transform_unlabeled
        self.use_global_stats = use_global_stats
        self.instance_seg = instance_seg
        self.labeled_random_patches_per_image = labeled_random_patches_per_image
        self.labeled_size_range_z = labeled_size_range_z
        self.labeled_size_range_xy = labeled_size_range_xy
        self.min_positive_voxels = min_positive_voxels
        self.unlabeled_random_crops_per_image = unlabeled_random_crops_per_image
        self.unlabeled_size_range_z = unlabeled_size_range_z
        self.unlabeled_size_range_xy = unlabeled_size_range_xy
        self.return_flag = return_flag
        self.final_zyx = final_size_zyx
        self.indices = indices
        self.test_quadrant = test_quadrant
        self.test_context_margin_xy = test_context_margin_xy
        self.validation_size = validation_size
        self.rng = random.Random(rng_seed)

        img_paths, msk_paths = scan_tnt_pairs(
            root_dir, images_subdir=images_subdir, masks_subdir=masks_subdir
        )
        gmin, gmax = compute_global_min_max(img_paths) if use_global_stats else (None, None)

        orig_labeled_images: List[np.ndarray] = []
        orig_labeled_masks: List[np.ndarray] = []
        orig_unlabeled_images: List[np.ndarray] = []

        for ip, mp in zip(img_paths, msk_paths):
            img = load_volume(
                ip, dtype=np.float32, normalize=True,
                use_global=use_global_stats, gmin=gmin, gmax=gmax,
            )
            if mp is not None and os.path.exists(mp):
                msk = load_volume(
                    mp, dtype=np.int32, normalize=False,
                    use_global=False, gmin=None, gmax=None,
                )
                orig_labeled_images.append(img)
                orig_labeled_masks.append(msk)
            else:
                orig_unlabeled_images.append(img)

        self.orig_labeled_images = orig_labeled_images
        self.orig_labeled_masks = orig_labeled_masks
        self.orig_unlabeled_images = orig_unlabeled_images

        unlabeled_images: List[np.ndarray] = []
        coords_small = suggest_square(self.test_quadrant) if self.test_quadrant is not None else None

        val_coords = None
        if self.test_quadrant is not None and self.validation_size is not None:
            vh, vw = self.validation_size
            val_coords = suggest_validation_coords(vh, vw, self.test_quadrant)

        if self.split == "train":
            labeled_images = [img.copy() for img in orig_labeled_images]
            labeled_masks = [msk.copy() for msk in orig_labeled_masks]
            unlabeled_images = [img.copy() for img in orig_unlabeled_images]

            if coords_small is not None:
                labeled_images, labeled_masks = mask_rect(
                    labeled_images, labeled_masks,
                    top=coords_small["top"], bottom=coords_small["bottom"],
                    left=coords_small["left"], right=coords_small["right"],
                    split="train",
                )
                if len(unlabeled_images) > 0:
                    unlabeled_images = mask_rect(
                        unlabeled_images, None,
                        top=coords_small["top"], bottom=coords_small["bottom"],
                        left=coords_small["left"], right=coords_small["right"],
                        split="train",
                    )

            if val_coords is not None:
                labeled_images, labeled_masks = mask_rect(
                    labeled_images, labeled_masks,
                    top=val_coords["top"], bottom=val_coords["bottom"],
                    left=val_coords["left"], right=val_coords["right"],
                    split="train",
                )
                if len(unlabeled_images) > 0:
                    unlabeled_images = mask_rect(
                        unlabeled_images, None,
                        top=val_coords["top"], bottom=val_coords["bottom"],
                        left=val_coords["left"], right=val_coords["right"],
                        split="train",
                    )

        elif self.split == "val":
            labeled_images = [img.copy() for img in orig_labeled_images]
            labeled_masks = [msk.copy() for msk in orig_labeled_masks]

            if coords_small is not None:
                labeled_images, labeled_masks = mask_rect(
                    labeled_images, labeled_masks,
                    top=coords_small["top"], bottom=coords_small["bottom"],
                    left=coords_small["left"], right=coords_small["right"],
                    split="train",
                )
            if val_coords is not None:
                labeled_images, labeled_masks = mask_rect(
                    labeled_images, labeled_masks,
                    top=val_coords["top"], bottom=val_coords["bottom"],
                    left=val_coords["left"], right=val_coords["right"],
                    split="test",
                )

        else:
            labeled_images = [img.copy() for img in orig_labeled_images]
            labeled_masks = [msk.copy() for msk in orig_labeled_masks]
            unlabeled_images = []

        self.labeled_images = labeled_images
        self.labeled_masks = labeled_masks
        self.unlabeled_images = unlabeled_images

        if len(self.labeled_images) > 0:

            if self.split == "test" and coords_small is not None:
                H = self.labeled_images[0].shape[1]
                W = self.labeled_images[0].shape[2]
                coords_big = expand_rectangle(coords_small, self.test_context_margin_xy, max_y=H, max_x=W)
                crops: List[Tuple[np.ndarray, np.ndarray]] = []

                for img_full, msk_full in zip(self.labeled_images, self.labeled_masks):
                    img_big = np.zeros_like(img_full, dtype=img_full.dtype)
                    img_big[:, coords_big["top"]:coords_big["bottom"] + 1,
                            coords_big["left"]:coords_big["right"] + 1] = \
                        img_full[:, coords_big["top"]:coords_big["bottom"] + 1,
                                 coords_big["left"]:coords_big["right"] + 1]

                    msk_small = np.zeros_like(msk_full, dtype=np.uint8)
                    msk_small[:, coords_small["top"]:coords_small["bottom"] + 1,
                              coords_small["left"]:coords_small["right"] + 1] = \
                        (msk_full[:, coords_small["top"]:coords_small["bottom"] + 1,
                                  coords_small["left"]:coords_small["right"] + 1] > 0).astype(np.uint8)

                    img_c, msk_c = crop_zeros(img_big, msk_small)
                    crops.append((img_c, msk_c))

                self.labeled_crops = crops

            elif self.split == "val":
                self.labeled_crops = []
                for img, msk in zip(self.labeled_images, self.labeled_masks):
                    img_c, msk_c = crop_zeros(img, msk)
                    self.labeled_crops.append((img_c, msk_c))

            else:
                self.labeled_crops = extract_all_crops(
                    self.labeled_images, self.labeled_masks, padding=self.padding
                )

                if self.indices is not None:
                    self.labeled_crops = [self.labeled_crops[i] for i in self.indices]

                if self.split == "train" and self.labeled_random_patches_per_image > 0:
                    for img, msk in zip(self.labeled_images, self.labeled_masks):
                        self.labeled_crops.extend(
                            sample_random_patches(
                                img, msk,
                                num_patches=self.labeled_random_patches_per_image,
                                size_range_z=self.labeled_size_range_z,
                                size_range_xy=self.labeled_size_range_xy,
                                min_positive_voxels=self.min_positive_voxels,
                                max_attempts=50,
                                rng=self.rng,
                            )
                        )
        else:
            self.labeled_crops = []

        self.unlabeled_per_image = (
            self.unlabeled_random_crops_per_image if self.split == "train" else 0
        )
        self.unlabeled_crops: List[Tuple[np.ndarray, np.ndarray]] = []
        if self.unlabeled_per_image > 0 and len(self.unlabeled_images) > 0:
            for img in self.unlabeled_images:
                self.unlabeled_crops.extend(
                    sample_random_patches(
                        img, None,
                        num_patches=self.unlabeled_per_image,
                        size_range_z=self.unlabeled_size_range_z,
                        size_range_xy=self.unlabeled_size_range_xy,
                        rng=self.rng,
                    )
                )

        self.total_unlabeled_slots = len(self.unlabeled_crops)
        self.supervised_len = len(self.labeled_crops)
        self.total_len = self.supervised_len + self.total_unlabeled_slots

    @staticmethod
    def _to_chwz(volume: np.ndarray) -> np.ndarray:
        return volume[np.newaxis, ...]

    @staticmethod
    def _pad_hw_to_multiple(volume: torch.Tensor, multiple: int = 16) -> torch.Tensor:
        _, _, h, w = volume.shape
        pad_h = (multiple - h % multiple) % multiple
        pad_w = (multiple - w % multiple) % multiple
        top = pad_h // 2
        bottom = pad_h - top
        left = pad_w // 2
        right = pad_w - left
        return F.pad(volume, pad=(left, right, top, bottom), mode="constant", value=0)

    def __len__(self) -> int:
        return self.total_len

    def _get_supervised_item(self, idx: int) -> Tuple[np.ndarray, np.ndarray, int]:
        imgc, mskc = self.labeled_crops[idx]
        if not self.instance_seg:
            mskc = (mskc > 0).astype(np.int32)

        sample = {"image": self._to_chwz(imgc), "mask": mskc}
        if self.transform_labeled is not None:
            sample = self.transform_labeled(image=sample["image"], mask=sample["mask"])
        image_t = sample["image"]
        mask_t = sample["mask"]

        if self.split == "train":
            if self.final_zyx is not None:
                image_t = center_crop_or_pad_after_transform(image_t, self.final_zyx, is_mask=False)
                mask_t = center_crop_or_pad_after_transform(mask_t, self.final_zyx, is_mask=True)
        else:
            _, z, y, x = image_t.shape
            y_new = int((y + 15) // 16 * 16)
            x_new = int((x + 15) // 16 * 16)
            image_t = center_crop_or_pad_after_transform(image_t, (z, y_new, x_new), is_mask=False)
            mask_t = center_crop_or_pad_after_transform(mask_t, (z, y_new, x_new), is_mask=True)

        return image_t, mask_t, 1

    def _get_unlabeled_item(self, uidx: int) -> Tuple[np.ndarray, np.ndarray, int]:
        if len(self.unlabeled_crops) == 0:
            raise IndexError("No unlabeled data available in this split.")
        if uidx < 0 or uidx >= len(self.unlabeled_crops):
            raise IndexError(
                f"Unlabeled index out of range: {uidx} (have {len(self.unlabeled_crops)})"
            )

        crop, _ = self.unlabeled_crops[uidx]
        image = self._to_chwz(crop)
        zmask = np.zeros_like(crop, dtype=np.int32)

        sample = {"image": image, "mask": zmask}
        if self.transform_unlabeled is not None:
            sample = self.transform_unlabeled(image=sample["image"], mask=sample["mask"])
        image_t = sample["image"]
        mask_t = sample["mask"]

        if self.final_zyx is not None:
            image_t = center_crop_or_pad_after_transform(image_t, self.final_zyx, is_mask=False)
            mask_t = center_crop_or_pad_after_transform(mask_t, self.final_zyx, is_mask=True)

        return image_t, mask_t, 0

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, Optional[int]]:
        if idx < self.supervised_len:
            image_t, mask_t, flag = self._get_supervised_item(idx)
        else:
            uidx = idx - self.supervised_len
            image_t, mask_t, flag = self._get_unlabeled_item(uidx)

        if isinstance(image_t, np.ndarray):
            image_t = torch.from_numpy(image_t.astype(np.float32))
        if isinstance(mask_t, np.ndarray):
            mask_t = torch.from_numpy(mask_t.astype(np.int32))

        return (image_t, mask_t, flag) if self.return_flag else (image_t, mask_t)


class TNTAsLAAdapter(torch.utils.data.Dataset):
    """
    Simple adapter to wrap SemiSupervisedTNTDataset for Lightning.

    Converts items into dictionaries with keys:
      - 'image': FloatTensor [1, Z, Y, X]
      - 'label': LongTensor [Z, Y, X]

    The unlabeled items still carry a label tensor (all zeros). We keep
    track of supervised vs. unsupervised samples via index ranges
    exposed externally (e.g. through `supervised_len`).
    """
    def __init__(self, base_ds) -> None:
        self.base = base_ds

    def __len__(self) -> int:
        return len(self.base)

    @property
    def supervised_len(self) -> int:
        return self.base.supervised_len

    def __getitem__(self, idx):
        image_t, mask_t, _flag = self.base[idx]
        image_t = image_t.float()
        label_t = mask_t.long()
        if label_t.ndim == 4 and label_t.shape[0] == 1:
            label_t = label_t[0]
        return {'image': image_t, 'label': label_t}


class TwoStreamBatchSampler(Sampler):
    """
    Iterate over two sets of indices to form each batch.

    Typical semi-supervised usage:
      • primary_indices   → labeled
      • secondary_indices → unlabeled

    Each batch has:
      - primary_batch_size   = batch_size - secondary_batch_size
      - secondary_batch_size = secondary_batch_size

    The primary indices are traversed once per epoch (single shuffle),
    while the secondary indices are shuffled eternally and re-used
    to fill the unlabeled portion of each batch.
    """
    def __init__(self,
                 primary_indices: Sequence[int],
                 secondary_indices: Sequence[int],
                 batch_size: int,
                 secondary_batch_size: int) -> None:
        self.primary_indices = primary_indices
        self.secondary_indices = secondary_indices
        self.secondary_batch_size = secondary_batch_size
        self.primary_batch_size = batch_size - secondary_batch_size

        assert len(self.primary_indices) >= self.primary_batch_size > 0
        assert len(self.secondary_indices) >= self.secondary_batch_size > 0

    def __iter__(self):
        primary_iter = iterate_once(self.primary_indices)
        secondary_iter = iterate_eternally(self.secondary_indices)
        return (
            primary_batch + secondary_batch
            for (primary_batch, secondary_batch)
            in zip(grouper(primary_iter, self.primary_batch_size),
                   grouper(secondary_iter, self.secondary_batch_size))
        )

    def __len__(self):
        return len(self.primary_indices) // self.primary_batch_size


def iterate_once(indices: Sequence[int]) -> np.ndarray:
    """Return a *single* shuffled permutation of the given indices."""
    return np.random.permutation(indices)


def iterate_eternally(indices: Sequence[int]) -> itertools.chain:
    """Yield an endless stream of shuffled indices from a pool."""

    def infinite_shuffles():
        while True:
            yield np.random.permutation(indices)

    return itertools.chain.from_iterable(infinite_shuffles())


def grouper(iterable, n: int):
    """Collect data into fixed-length chunks/lists."""
    args = [iter(iterable)] * n
    return zip(*args)


def _worker_init_fn(worker_id: int, base_seed: int = 1337):
    """Deterministic dataloader seeding across workers."""
    random.seed(base_seed + worker_id)


class TNTDataModule(pl.LightningDataModule):
    """
    PyTorch Lightning DataModule for semi-supervised TNT segmentation.

    Splits:
      - train: mixed labeled + unlabeled using TwoStreamBatchSampler
      - val:   labeled-only, dedicated validation rectangle
      - test:  labeled-only, test quadrant + context margin

    All split logic is handled inside :class:`SemiSupervisedTNTDataset`.
    """
    def __init__(
            self,
            root_path: str,
            batch_size: int = 4,
            labeled_bs: int = 2,
            num_workers: int = 4,
            padding: Tuple[int, int, int] = (3, 90, 90),
            final_size_zyx: Tuple[int, int, int] = (16, 128, 128),
            use_global_stats: bool = False,
            labeled_random_patches_per_image: int = 75,
            labeled_size_range_z: Tuple[int, int] = (3, 7),
            labeled_size_range_xy: Tuple[int, int] = (90, 128),
            min_positive_voxels: int = 10,
            train_transform_labeled=None,
            train_transform_unlabeled=None,
            test_transform=None,
            unlabeled_random_crops_per_image: int = 10,
            unlabeled_size_range_z: Tuple[int, int] = (3, 7),
            unlabeled_size_range_xy: Tuple[int, int] = (90, 128),
            eval_split: str = "test",   # kept for backwards compatibility (unused)
            seed: int = 13,
            val_ratio: float = 0.25,    # kept for backwards compatibility (unused)
            test_quadrant: Optional[int] = None,
            test_context_margin_xy: int | Tuple[int, int] = 0,
            validation_size: Optional[Tuple[int, int]] = (128, 128),
    ) -> None:
        super().__init__()
        self.save_hyperparameters()

        self.train_ds = None
        self.val_ds = None
        self.test_ds = None
        self.batch_sampler = None

    def setup(self, stage: Optional[str] = None) -> None:
        hp = self.hparams

        # ------------------------- TRAIN SPLIT -------------------------
        train_ds_raw = SemiSupervisedTNTDataset(
            root_dir=hp.root_path,
            split="train",
            transform_labeled=hp.train_transform_labeled,
            transform_unlabeled=hp.train_transform_unlabeled,
            padding=tuple(hp.padding),
            final_size_zyx=tuple(hp.final_size_zyx),
            use_global_stats=bool(hp.use_global_stats),
            instance_seg=False,
            labeled_random_patches_per_image=int(hp.labeled_random_patches_per_image),
            labeled_size_range_z=tuple(hp.labeled_size_range_z),
            labeled_size_range_xy=tuple(hp.labeled_size_range_xy),
            min_positive_voxels=int(hp.min_positive_voxels),
            unlabeled_random_crops_per_image=int(hp.unlabeled_random_crops_per_image),
            unlabeled_size_range_z=tuple(hp.unlabeled_size_range_z),
            unlabeled_size_range_xy=tuple(hp.unlabeled_size_range_xy),
            rng_seed=int(hp.seed),
            return_flag=True,
            indices=None,
            test_quadrant=hp.test_quadrant,
            test_context_margin_xy=hp.test_context_margin_xy,
            validation_size=hp.validation_size,
        )
        self.train_ds = TNTAsLAAdapter(train_ds_raw)

        val_ds_raw = SemiSupervisedTNTDataset(
            root_dir=hp.root_path,
            split="val",
            transform_labeled=hp.test_transform,
            transform_unlabeled=None,
            padding=tuple(hp.padding),
            final_size_zyx=tuple(hp.final_size_zyx),
            use_global_stats=bool(hp.use_global_stats),
            instance_seg=False,
            labeled_random_patches_per_image=0,
            labeled_size_range_z=tuple(hp.labeled_size_range_z),
            labeled_size_range_xy=tuple(hp.labeled_size_range_xy),
            min_positive_voxels=int(hp.min_positive_voxels),
            unlabeled_random_crops_per_image=0,
            unlabeled_size_range_z=tuple(hp.unlabeled_size_range_z),
            unlabeled_size_range_xy=tuple(hp.unlabeled_size_range_xy),
            rng_seed=int(hp.seed),
            return_flag=True,
            indices=None,
            test_quadrant=hp.test_quadrant,
            test_context_margin_xy=hp.test_context_margin_xy,
            validation_size=hp.validation_size,
        )
        self.val_ds = TNTAsLAAdapter(val_ds_raw)

        test_ds_raw = SemiSupervisedTNTDataset(
            root_dir=hp.root_path,
            split="test",
            transform_labeled=hp.test_transform,
            transform_unlabeled=None,
            padding=tuple(hp.padding),
            final_size_zyx=tuple(hp.final_size_zyx),
            use_global_stats=bool(hp.use_global_stats),
            instance_seg=False,
            labeled_random_patches_per_image=0,
            labeled_size_range_z=tuple(hp.labeled_size_range_z),
            labeled_size_range_xy=tuple(hp.labeled_size_range_xy),
            min_positive_voxels=int(hp.min_positive_voxels),
            unlabeled_random_crops_per_image=0,
            unlabeled_size_range_z=tuple(hp.unlabeled_size_range_z),
            unlabeled_size_range_xy=tuple(hp.unlabeled_size_range_xy),
            rng_seed=int(hp.seed),
            return_flag=True,
            indices=None,
            test_quadrant=hp.test_quadrant,
            test_context_margin_xy=hp.test_context_margin_xy,
            validation_size=hp.validation_size,
        )
        self.test_ds = TNTAsLAAdapter(test_ds_raw)

        self.batch_sampler = None
        if stage in (None, "fit", "train"):
            batch_size = int(hp.batch_size)
            labeled_bs = int(hp.labeled_bs)
            sec_bs = batch_size - labeled_bs

            labeled_idxs = list(range(train_ds_raw.supervised_len))
            unlabeled_idxs = list(range(train_ds_raw.supervised_len, len(train_ds_raw)))

            if 0 < labeled_bs <= len(labeled_idxs) and 0 < sec_bs <= len(unlabeled_idxs):
                self.batch_sampler = TwoStreamBatchSampler(
                    primary_indices=labeled_idxs,
                    secondary_indices=unlabeled_idxs,
                    batch_size=batch_size,
                    secondary_batch_size=sec_bs,
                )

    def train_dataloader(self):
        if self.batch_sampler is not None:
            return DataLoader(
                self.train_ds,
                batch_sampler=self.batch_sampler,
                num_workers=int(self.hparams.num_workers),
                pin_memory=True,
                worker_init_fn=_worker_init_fn,
            )
        else:
            return DataLoader(
                self.train_ds,
                batch_size=int(self.hparams.batch_size),
                shuffle=True,
                num_workers=int(self.hparams.num_workers),
                pin_memory=True,
                worker_init_fn=_worker_init_fn,
            )

    def val_dataloader(self):
        return DataLoader(
            self.val_ds,
            batch_size=1,
            shuffle=False,
            num_workers=int(self.hparams.num_workers),
            pin_memory=True,
        )

    def test_dataloader(self):
        return DataLoader(
            self.test_ds,
            batch_size=1,
            shuffle=False,
            num_workers=int(self.hparams.num_workers),
            pin_memory=True,
        )
