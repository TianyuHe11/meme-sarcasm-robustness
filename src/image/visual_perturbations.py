"""Proposed, deterministic visual perturbations for both project models.

Protocol: original RGB image -> the pinned official CLIP processor's resize and
center crop to 224 x 224 -> visual perturbation in RGB [0, 1] -> CLIP normalization.
The implementation obtains CLIP's exact clean normalized tensor first, then
inverts only channel normalization to recover the RGB tensor used for perturbation.
No resize, crop, or uint8 quantization is added. For clean inference, callers MUST
use the first tensor returned by ``prepare_pixels`` directly.

This module never opens, writes, or edits original image files. The gray image is
an input-missing proxy; it is not a zero feature vector or a removed image branch.
Parameters remain a proposed protocol until agreed with the multimodal group.
"""
from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping, Sequence

import torch
from torchvision.transforms.functional import gaussian_blur


PROTOCOL_VERSION = "visual_v1_proposed"
DEFAULT_PERTURBATION_SEED = 2026
GRAY_RGB = (128, 128, 128)
PROCESSING_STAGE = "after_official_CLIP_resize_center_crop_before_normalization"
CONDITIONS = (
    {"name": "clean", "perturbation": "clean", "severity": 0},
    {"name": "blur_sigma1", "perturbation": "gaussian_blur", "severity": 1},
    {"name": "blur_sigma2", "perturbation": "gaussian_blur", "severity": 2},
    {"name": "blur_sigma4", "perturbation": "gaussian_blur", "severity": 4},
    {"name": "occlusion_10", "perturbation": "occlusion", "severity": 0.10},
    {"name": "occlusion_25", "perturbation": "occlusion", "severity": 0.25},
    {"name": "occlusion_40", "perturbation": "occlusion", "severity": 0.40},
    {"name": "gray", "perturbation": "gray", "severity": 1},
)


def _validate_pixels(pixels: torch.Tensor) -> None:
    if not isinstance(pixels, torch.Tensor) or pixels.ndim != 4 or pixels.shape[1] != 3:
        raise ValueError("Expected RGB tensor of shape [N, 3, H, W].")
    if not all(int(n) > 0 for n in pixels.shape):
        raise ValueError("Image batches and spatial dimensions must be nonempty.")
    if pixels.dtype != torch.float32 or pixels.device.type != "cpu":
        raise ValueError("Protocol inputs must be CPU float32 tensors.")
    if not bool(torch.isfinite(pixels).all()):
        raise ValueError("Image tensor contains NaN or infinity.")
    if float(pixels.min()) < 0 or float(pixels.max()) > 1:
        raise ValueError("RGB pixels must be in [0, 1].")


def _normalization_vectors(image_processor):
    mean = torch.tensor(image_processor.image_mean, dtype=torch.float32).reshape(1, -1, 1, 1)
    std = torch.tensor(image_processor.image_std, dtype=torch.float32).reshape(1, -1, 1, 1)
    if mean.shape != (1, 3, 1, 1) or std.shape != (1, 3, 1, 1):
        raise ValueError("Expected three-channel CLIP image mean and standard deviation.")
    if not bool(torch.isfinite(mean).all() and torch.isfinite(std).all() and (std > 0).all()):
        raise ValueError("Invalid CLIP normalization parameters.")
    return mean, std


def prepare_pixels(processor, images):
    """Return exact clean normalized pixels, RGB pixels, channel mean and std.

    ``images`` must already be RGB PIL images, normally obtained with the
    repository's ``src.common.data.load_image``. The official processor remains
    the authority for geometry. Clean pixels are returned unchanged in value.
    """
    if not images:
        raise ValueError("No images supplied.")
    if any(getattr(image, "mode", None) != "RGB" for image in images):
        raise ValueError("Load images as RGB with the repository's load_image first.")
    image_processor = getattr(processor, "image_processor", processor)
    mean, std = _normalization_vectors(image_processor)
    result = processor(images=images, return_tensors="pt")
    normalized = result["pixel_values"]
    if not isinstance(normalized, torch.Tensor):
        raise TypeError("The official processor did not return a tensor.")
    normalized = normalized.detach().to(device="cpu", dtype=torch.float32).clone()
    if normalized.shape != (len(images), 3, 224, 224):
        raise ValueError(f"This protocol requires [N, 3, 224, 224], got {tuple(normalized.shape)}.")
    if not bool(torch.isfinite(normalized).all()):
        raise ValueError("The processor returned nonfinite values.")
    rgb01 = normalized * std + mean
    # Only floating-point inversion roundoff may be clipped; a material range
    # mismatch should fail rather than silently alter the clean preprocessing.
    if float(rgb01.min()) < -1e-5 or float(rgb01.max()) > 1.00001:
        raise ValueError("Processor normalization is incompatible with the declared mean/std.")
    rgb01 = rgb01.clamp(0, 1)
    _validate_pixels(rgb01)
    return normalized, rgb01, mean, std


def normalize_pixels(rgb01: torch.Tensor, mean: torch.Tensor, std: torch.Tensor):
    """Normalize perturbed RGB tensors without changing their geometry."""
    _validate_pixels(rgb01)
    if mean.shape != (1, 3, 1, 1) or std.shape != (1, 3, 1, 1):
        raise ValueError("Expected mean/std of shape [1, 3, 1, 1].")
    if mean.device.type != "cpu" or std.device.type != "cpu":
        raise ValueError("Normalization constants must be on CPU.")
    if not bool(torch.isfinite(mean).all() and torch.isfinite(std).all() and (std > 0).all()):
        raise ValueError("Invalid normalization constants.")
    return (rgb01 - mean) / std


def _position(sample_id: str, seed: int, image_width: int, image_height: int,
              mask_width: int, mask_height: int):
    # Integer arithmetic avoids float-to-integer rounding discrepancies. The
    # same two quantiles are reused at every severity, independent of batch order
    # and model training seed. Different severities need not be nested masks.
    raw = hashlib.sha256(f"{seed}\0{sample_id}".encode("utf-8")).digest()
    ux = int.from_bytes(raw[:8], "big")
    uy = int.from_bytes(raw[8:16], "big")
    left = (ux * (image_width - mask_width + 1)) >> 64
    top = (uy * (image_height - mask_height + 1)) >> 64
    return left, top


def apply_condition(rgb01: torch.Tensor, sample_ids: Sequence[str], condition: Mapping,
                    perturbation_seed: int = DEFAULT_PERTURBATION_SEED):
    """Return new RGB tensors and deterministic per-sample metadata.

    Occlusion replaces exactly round(severity * H * W) pixels with RGB(128,128,128).
    The shape is a near-square block, with a left-aligned partial final row when
    necessary. ``bbox`` uses [left, top, width, height], not endpoint coordinates.
    Input tensors and the supplied condition dictionary are never mutated.
    """
    _validate_pixels(rgb01)
    if len(sample_ids) != rgb01.shape[0] or any(not isinstance(s, str) or not s for s in sample_ids):
        raise ValueError("One nonempty string sample_id is required for each image.")
    if len(set(sample_ids)) != len(sample_ids):
        raise ValueError("Duplicate sample IDs within a batch are not permitted.")
    if isinstance(perturbation_seed, bool) or not isinstance(perturbation_seed, int):
        raise ValueError("perturbation_seed must be an integer.")
    name, kind = condition.get("name"), condition.get("perturbation")
    severity = condition.get("severity")
    if not isinstance(name, str) or not name:
        raise ValueError("Condition needs a nonempty name.")
    if isinstance(severity, bool) or not isinstance(severity, (int, float)) or not math.isfinite(severity):
        raise ValueError("Condition severity must be finite and numeric.")
    _, _, height, width = rgb01.shape
    rows = [{"protocol_version": PROTOCOL_VERSION, "sample_id": sample_id,
             "condition": name, "perturbation": kind, "severity": severity,
             "perturbation_seed": perturbation_seed, "input_width": width,
             "input_height": height, "processing_stage": PROCESSING_STAGE}
            for sample_id in sample_ids]
    pixels = rgb01.clone()
    if kind == "clean":
        if severity != 0:
            raise ValueError("Clean severity must equal 0.")
    elif kind == "gaussian_blur":
        if severity <= 0:
            raise ValueError("Gaussian sigma must be positive.")
        radius = math.ceil(3 * severity)
        kernel = 2 * radius + 1
        if radius >= min(height, width):
            raise ValueError("Gaussian padding radius must be smaller than the image dimensions.")
        pixels = gaussian_blur(pixels, [kernel, kernel], [float(severity), float(severity)])
        pixels = pixels.clamp(0, 1)  # remove convolution roundoff only
        for row in rows:
            row.update(sigma_pixels=float(severity), kernel_size=kernel, padding="reflect")
    elif kind == "occlusion":
        if not 0 < severity <= 1:
            raise ValueError("Occlusion area fraction must be in (0, 1].")
        count = round(float(severity) * height * width)
        if count < 1:
            raise ValueError("Occlusion must cover at least one pixel.")
        block_width = min(width, max(math.ceil(count / height), round(math.sqrt(count))))
        full_rows, partial = divmod(count, block_width)
        block_height = full_rows + int(partial > 0)
        for index, (sample_id, row) in enumerate(zip(sample_ids, rows)):
            left, top = _position(sample_id, perturbation_seed, width, height, block_width, block_height)
            pixels[index, :, top:top + full_rows, left:left + block_width] = 128 / 255
            if partial:
                pixels[index, :, top + full_rows, left:left + partial] = 128 / 255
            row.update(target_area_fraction=float(severity), masked_pixels=count,
                       actual_fraction=count / (height * width),
                       bbox=[left, top, block_width, block_height], left=left, top=top,
                       width=block_width, height=block_height, full_rows=full_rows,
                       partial_row_pixels=partial, fill_rgb=list(GRAY_RGB),
                       shape="near_square_with_partial_final_row",
                       position_rule="SHA256(seed + NUL + sample_id), two uint64 quantiles over valid top-left positions")
    elif kind == "gray":
        if severity != 1:
            raise ValueError("Gray placeholder severity must equal 1.")
        pixels.fill_(128 / 255)
        for row in rows:
            row.update(fill_rgb=list(GRAY_RGB), missing_input_proxy=True,
                       feature_zeroing=False, branch_removed=False)
    else:
        raise ValueError(f"Unsupported perturbation: {kind!r}")
    return pixels, rows
