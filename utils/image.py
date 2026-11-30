import os

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.transforms import functional as TF


def tensor2img(x):
    """convert 0~1 FloatTensor to 0~255 uint8 image"""
    return (255 * torch.clip(x.cpu(), 0, 1)).type(torch.uint8)


def mse2psnr(x):
    """return psnr"""
    return -10.0 * torch.log(x) / torch.log(torch.ones_like(x) * 10.0)


def apply_gamma_curve(image: torch.Tensor) -> torch.Tensor:
    """Apply standard sRGB gamma curve
    Args:
        image: 0-1 normalized tensor
    Returns:
        result: gamma curve applied image
    """
    rst = torch.empty_like(image)
    low_mask = image <= 0.0031308
    high_mask = low_mask.bitwise_not()
    rst[low_mask] = 12.92 * image[low_mask]
    rst[high_mask] = 1.055 * torch.pow(image[high_mask], 1 / 2.4) - 0.055
    return rst


def remove_gamma_curve(image: torch.Tensor) -> torch.Tensor:
    """ """
    rst = torch.empty_like(image)
    low_mask = image < 0.04045
    high_mask = low_mask.bitwise_not()

    rst[low_mask] = image[low_mask] / 12.92
    rst[high_mask] = torch.pow((image[high_mask] + 0.055) / 1.055, 2.4)
    return rst


def rgb_to_hsv(rgb: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    # https://kornia.readthedocs.io/en/latest/_modules/kornia/color/hsv.html

    max_rgb, argmax_rgb = rgb.max(-1)
    min_rgb, argmin_rgb = rgb.min(-1)
    deltac = max_rgb - min_rgb

    v = max_rgb
    s = deltac / (max_rgb + eps)

    deltac = torch.where(deltac == 0, torch.ones_like(deltac), deltac)
    rc, gc, bc = torch.unbind((max_rgb.unsqueeze(-1) - rgb), dim=-1)

    h1 = bc - gc
    h2 = (rc - bc) + 2.0 * deltac
    h3 = (gc - rc) + 4.0 * deltac

    h = torch.stack((h1, h2, h3), dim=-1) / deltac.unsqueeze(-1)
    h = torch.gather(h, dim=-1, index=argmax_rgb.unsqueeze(-1)).squeeze(-1)
    h = (h / 6.0) % 1.0  # 0.0 ~ 1.0

    return torch.stack((h, s, v), dim=-1)


def hsv_to_rgb(hsv: torch.Tensor) -> torch.Tensor:
    h: torch.Tensor = hsv[..., 0]
    s: torch.Tensor = hsv[..., 1]
    v: torch.Tensor = hsv[..., 2]

    hi: torch.Tensor = torch.floor(h * 6) % 6
    f: torch.Tensor = ((h * 6) % 6) - hi
    one: torch.Tensor = torch.tensor(1.0, device=hsv.device, dtype=hsv.dtype)
    p: torch.Tensor = v * (one - s)
    q: torch.Tensor = v * (one - f * s)
    t: torch.Tensor = v * (one - (one - f) * s)

    hi = hi.long()
    indices: torch.Tensor = torch.stack([hi, hi + 6, hi + 12], dim=-1)
    out = torch.stack((v, q, p, p, t, v, t, v, v, q, p, p, p, p, t, v, v, q), dim=-1)
    out = torch.gather(out, -1, indices)

    return out


def pil_resize_and_pad(image, desired_size=(512, 512), interpolation=Image.LANCZOS):
    """
    Make top-bottom border
    """
    # Don't resize if already desired size (Avoid aliasing problem)
    if image.size == desired_size:
        return image, (0, 0, 0, 0)

    # Calculate the scale factor
    scale_factor = min(desired_size[0] / image.width, desired_size[1] / image.height)

    # Resize the image
    resized_image = image.resize(
        (int(image.width * scale_factor), int(image.height * scale_factor)), interpolation
    )

    # Create a new blank image with the desired size and black border
    new_image = Image.new("RGB", desired_size, color=(0, 0, 0))

    # Paste the resized image onto the new image, centered
    new_image.paste(
        resized_image,
        (
            (desired_size[0] - resized_image.width) // 2,
            (desired_size[1] - resized_image.height) // 2,
        ),
    )

    left_margin = (desired_size[0] - resized_image.width) // 2
    right_margin = desired_size[0] - resized_image.width - left_margin
    top_margin = (desired_size[1] - resized_image.height) // 2
    bottom_margin = desired_size[1] - resized_image.height - top_margin

    return new_image, (left_margin, top_margin, right_margin, bottom_margin)


def numpy_resize_and_pad(image, desired_size=(512, 512), interpolation=Image.LANCZOS):
    image, (lm, tm, rm, bm) = pil_resize_and_pad(
        Image.fromarray(image), desired_size, interpolation
    )
    return np.array(image), (lm, tm, rm, bm)


def tensor_resize_and_pad(image, desired_size=(512, 512)):
    if image.ndim == 2:
        image = image.unsqueeze(0)
    image_size = (image.shape[-1], image.shape[-2])

    if image_size == desired_size:
        return image, (0, 0, 0, 0)

    # Calculate the scale factor
    scale_factor = min(desired_size[0] / image_size[0], desired_size[1] / image_size[1])

    # Resize the image
    resized_image = TF.resize(
        image, (int(image_size[1] * scale_factor), int(image_size[0] * scale_factor))
    )
    resized_image_size = (resized_image.shape[-1], resized_image.shape[-2])

    # Create a new blank image with the desired size and black border
    new_image_shape = list(image.shape)
    new_image_shape[-1] = desired_size[0]
    new_image_shape[-2] = desired_size[1]
    new_image = torch.zeros(new_image_shape, dtype=image.dtype, device=image.device)
    # Paste the resized image onto the new image, centered
    top = (desired_size[1] - resized_image_size[1]) // 2
    left = (desired_size[0] - resized_image_size[0]) // 2
    new_image[..., top : top + resized_image_size[1], left : left + resized_image_size[0]] = (
        resized_image
    )

    left_margin = left
    right_margin = desired_size[0] - resized_image_size[0] - left_margin
    top_margin = top
    bottom_margin = desired_size[1] - resized_image_size[1] - top_margin

    if image.ndim == 2:
        new_image = new_image.squeeze(0)

    return new_image, (left_margin, top_margin, right_margin, bottom_margin)


def save_image(image, path):
    parent = os.path.dirname(path)
    os.makedirs(parent, exist_ok=True)
    TF.to_pil_image(image.clamp(min=0.0, max=1.0)).save(path)


def dilate_mask(mask, dilate_factor=15):
    mask = mask.astype(np.uint8)
    mask = cv2.dilate(mask, np.ones((dilate_factor, dilate_factor), np.uint8), iterations=1)
    return mask


# def dilate_mask_sep(mask, dilate_factor=15):
#     mask = mask.astype(np.uint8)
#     kx = cv2.getStructuringElement(cv2.MORPH_RECT, (dilate_factor, 1))
#     ky = cv2.getStructuringElement(cv2.MORPH_RECT, (1, dilate_factor))
#     mask = cv2.dilate(mask, kx, iterations=1)  # horizontal
#     mask = cv2.dilate(mask, ky, iterations=1)  # vertical
#     return mask


def dilate_mask_batched(masks, dilate_factor=15):
    if dilate_factor % 2 == 0:
        raise ValueError("dilate_factor must be an odd number.")
    if not isinstance(masks, torch.Tensor):
        raise TypeError("Input masks must be a PyTorch tensor.")
    if masks.dim() != 3:
        raise ValueError(
            f"Input tensor must be 3-dimensional (N, H, W), but got {masks.dim()} dimensions."
        )

    n, h, w = masks.shape
    masks_4d = masks.unsqueeze(1).float()
    padding = (dilate_factor - 1) // 2

    dilated_masks_4d = F.max_pool2d(masks_4d, kernel_size=dilate_factor, stride=1, padding=padding)

    return dilated_masks_4d.squeeze(1)


def erode_mask(mask, dilate_factor=15):
    mask = mask.astype(np.uint8)
    mask = cv2.erode(mask, np.ones((dilate_factor, dilate_factor), np.uint8), iterations=1)
    return mask
