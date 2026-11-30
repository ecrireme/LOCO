import math
from math import ceil, log2
from typing import Optional, Tuple, Union

import kornia
import numpy as np
import torch
import torchvision.ops as ops
from PIL import Image
from torch.nn import functional as F


def dot(a: torch.Tensor, b: torch.Tensor):
    return torch.sum(a * b, dim=-1, keepdim=True)


def lambertian_reflection(
    albedo: torch.Tensor,
    normal: torch.Tensor,
    win: torch.Tensor,
    return_lambert=False,
):
    ion = dot(win, normal).clamp(min=0)
    reflect = albedo / torch.pi * ion
    if return_lambert:
        return reflect, ion[..., 0]
    return reflect


def disney_reflection(
    albedo: torch.Tensor,
    roughness: torch.Tensor,
    metallic: torch.Tensor,
    normal: torch.Tensor,
    win: torch.Tensor,
    wout: torch.Tensor,
    return_lambert=False,
    use_metallic=True,
):
    """
    [specular] D * F * G / (n * wi) * (n * wo)
    [diffuse] + (1 - m) / pi * albedo

    return (specular + diffuse) * lamertian-law(win * n)


    D = 1 / (pi * r^2) * e^(2/(r^2) * (h * n - 1))
    F = F0 + (1 - F0)(1 - (wo * h)^5) where F0 = 0.04 * (1 - m) + b*m
    G = 2 * wi * n / (wi * n + sqrt(r ** 2 + (1 - r ** 2) * (wi * n) ** 2)) * 2 * wo * n / (wo * n + sqrt(r ** 2 + (1 - r ** 2) * (wo * n) ** 2))
    h is the half vector between the incident direction ω iand the viewing direction ω o
    """
    EPS = 1e-7

    h = F.normalize(win + wout, dim=-1)
    noh = dot(normal, h).clamp(min=0)
    ooh = dot(wout, h).clamp(min=0)
    ion = dot(win, normal).clamp(min=0)
    oon = dot(wout, normal).clamp(min=0)

    if use_metallic:

        def f_diffuse(a: torch.Tensor, m: torch.Tensor):
            return (1 - m) * a / torch.pi

        def f_specular(
            albedo: torch.Tensor,
            roughness: torch.Tensor,
            metallic: torch.Tensor,
            h_d_n: torch.Tensor,
            h_d_o: torch.Tensor,
            n_d_i: torch.Tensor,
            n_d_o: torch.Tensor,
        ):
            # used in SG, wrongly normalized
            def _d_sg(r: torch.Tensor, cos: torch.Tensor):
                r2 = (r**4).clamp(min=EPS)
                amp = 1 / (r2 * np.pi)
                sharp = 2 / r2
                return amp * torch.exp(sharp * (cos - 1))

            D = _d_sg(roughness, h_d_n)

            # Fresnel term F
            F_0 = 0.04 * (1 - metallic) + albedo * metallic
            F = F_0 + (1.0 - F_0) * ((1.0 - h_d_o) ** 5)
            # F = F_0 + (1.0 - F_0) * (1.0 - (h_d_o**5))

            # geometry term V, we use V = G / (4 * cos * cos) here
            def _v_schlick_ggx(r: torch.Tensor, cos: torch.Tensor):
                # r2 = ((1 + r) ** 2) / 8
                # r2 = (r**4) / 2
                r2 = (r**2) / 2
                return 0.5 / (cos * (1 - r2) + r2).clamp(min=EPS)

            V = _v_schlick_ggx(roughness, n_d_i) * _v_schlick_ggx(roughness, n_d_o)

            return D * F * V

        if albedo.ndim != metallic.ndim:
            metallic = metallic[..., None]
        if albedo.ndim != roughness.ndim:
            roughness = roughness[..., None]

        fd = f_diffuse(albedo, metallic)
        fs = f_specular(albedo, roughness, metallic, noh, ooh, ion, oon).clamp(0.0, 1.0)
    else:

        def f_diffuse(a: torch.Tensor, f: torch.Tensor):
            return (1 - f) * a / torch.pi

        def f_specular(
            roughness: torch.Tensor,
            f: torch.Tensor,
            h_d_n: torch.Tensor,
            n_d_i: torch.Tensor,
            n_d_o: torch.Tensor,
        ):
            # used in SG, wrongly normalized
            def _d_sg(r: torch.Tensor, cos: torch.Tensor):
                r2 = (r**4).clamp(min=EPS)
                amp = 1 / (r2 * np.pi)
                sharp = 2 / r2
                return amp * torch.exp(sharp * (cos - 1))

            D = _d_sg(roughness, h_d_n)

            # a = roughness**2
            # D = (a**2) / (math.pi * ((a**2 - 1) * h_d_n**2 + 1) ** 2).clamp(min=EPS)

            # Fresnel term F
            F = f

            # geometry term V
            # def _v_schlick_ggx(a: torch.Tensor, cos: torch.Tensor):
            #     r2 = ((1 + a) ** 2) / 8
            #     return cos / (cos * (1 - r2) + r2).clamp(min=EPS)
            # V = _v_schlick_ggx(a, n_d_i) * _v_schlick_ggx(a, n_d_o) / 4.0

            def _v_schlick_ggx(r: torch.Tensor, cos: torch.Tensor):
                r2 = (r**2) / 2
                return 0.5 / (cos * (1 - r2) + r2).clamp(min=EPS)

            V = _v_schlick_ggx(roughness, n_d_i) * _v_schlick_ggx(roughness, n_d_o)

            return D * F * V

        if albedo.ndim != roughness.ndim:
            roughness = roughness[..., None]

        f = 0.04 + (1 - 0.04) * ((1 - ooh) ** 5)

        fd = f_diffuse(albedo, f)
        fs = f_specular(roughness, f, noh, ion, oon).clamp(0.0, 1.0)

    reflect = (fd + fs) * ion
    if return_lambert:
        return reflect, ion[..., 0]

    return reflect


def qvec2rotmat(qvec):
    return np.array(
        [
            [
                1 - 2 * qvec[2] ** 2 - 2 * qvec[3] ** 2,
                2 * qvec[1] * qvec[2] - 2 * qvec[0] * qvec[3],
                2 * qvec[3] * qvec[1] + 2 * qvec[0] * qvec[2],
            ],
            [
                2 * qvec[1] * qvec[2] + 2 * qvec[0] * qvec[3],
                1 - 2 * qvec[1] ** 2 - 2 * qvec[3] ** 2,
                2 * qvec[2] * qvec[3] - 2 * qvec[0] * qvec[1],
            ],
            [
                2 * qvec[3] * qvec[1] - 2 * qvec[0] * qvec[2],
                2 * qvec[2] * qvec[3] + 2 * qvec[0] * qvec[1],
                1 - 2 * qvec[1] ** 2 - 2 * qvec[2] ** 2,
            ],
        ]
    )


def focal2fov(focal, pixels):
    if isinstance(focal, torch.Tensor):
        fun = torch.atan
    elif isinstance(focal, np.ndarray):
        fun = np.atan
    else:
        fun = math.atan
    return 2 * fun(pixels / (2 * focal))


# def focal2fov(focal, pixels):
#     return 2 * torch.atan(pixels / (2 * focal))


# def get_camera_rays(h, w, flen_x, flen_y, device="cpu"):
#     x, y = torch.meshgrid(
#         torch.arange(w, device=device), torch.arange(h, device=device), indexing="xy"
#     )
#     if isinstance(flen_x, torch.Tensor):
#         flen_x = flen_x.unsqueeze(-1).unsqueeze(-1)
#     if isinstance(flen_y, torch.Tensor):
#         flen_y = flen_y.unsqueeze(-1).unsqueeze(-1)

#     x = (x + 0.5 - w * 0.5) / flen_x
#     y = (y + 0.5 - h * 0.5) / flen_y
#     z = torch.ones_like(x)

#     rays = torch.stack([x, y, z], dim=-1)
#     return rays


def get_camera_rays_general(
    h, w, flen_x, flen_y, c2w=None, w2c=None, device=None, dtype=torch.float32
):
    x, y = torch.meshgrid(
        torch.arange(w, device=device), torch.arange(h, device=device), indexing="xy"
    )
    if isinstance(flen_x, torch.Tensor):
        flen_x = flen_x.unsqueeze(-1).unsqueeze(-1)
    if isinstance(flen_y, torch.Tensor):
        flen_y = flen_y.unsqueeze(-1).unsqueeze(-1)

    x = (x + 0.5 - w * 0.5) / flen_x
    y = (y + 0.5 - h * 0.5) / flen_y
    z = torch.ones_like(x)

    rays_d = torch.stack([x, y, z], dim=-1)
    if c2w is None and w2c is None:
        return torch.zeros_like(rays_d), rays_d

    if c2w is None and w2c is not None:
        c2w = torch.inverse(w2c.float())

    rays_d = torch.einsum("...hwc,...jc->...hwj", rays_d, c2w[..., :3, :3])
    rays_o = torch.empty_like(rays_d)
    rays_o[:] = c2w[..., :3, 3].unsqueeze(-2).unsqueeze(-2)
    return rays_o.to(dtype=dtype), rays_d.to(dtype=dtype)


def resize(image: Image, size: int):
    w, h = image.size
    scale = size / max(w, h)
    new_w, new_h = int(round(w * scale)), int(round(h * scale))
    if max(w, h) > size:
        interp = Image.LANCZOS
    elif max(w, h) <= size:
        interp = Image.BICUBIC
    image = image.resize((new_w, new_h), interp)
    return image, scale


def get_equirectangular_directions(H, W, hemi=False, device="cpu"):
    theta = torch.linspace(-math.pi, math.pi, W + 1, device=device)[:-1] + math.pi / W
    phi = torch.linspace(math.pi / 2.0, 0.0 if hemi else (-math.pi / 2.0), H + 1, device=device)[
        :-1
    ] + ((math.pi / H / 4.0) if hemi else (math.pi / H / 2.0))

    phi, theta = torch.meshgrid(phi, theta)
    directions = torch.stack(
        [
            torch.cos(phi) * torch.sin(theta),
            -torch.sin(phi),
            torch.cos(phi) * torch.cos(theta),
        ],
        dim=-1,
    )

    return phi, theta, directions


def directions_to_equirectangular_uv(direction, H, W):
    x, y, z = direction[..., 0], direction[..., 1], direction[..., 2]

    theta = torch.atan2(x, z)
    phi = torch.asin(-y)
    u = (theta + math.pi) / (2 * math.pi) * W
    v = H - (phi + math.pi / 2) / math.pi * H

    return torch.stack([u, v], dim=-1)


def grid_sample(image, optical):
    N, C, IH, IW = image.shape
    _, H, W, _ = optical.shape

    ix = optical[..., 0]
    iy = optical[..., 1]

    ix = ((ix + 1) / 2) * (IW - 1)
    iy = ((iy + 1) / 2) * (IH - 1)
    with torch.no_grad():
        ix_nw = torch.floor(ix)
        iy_nw = torch.floor(iy)
        ix_ne = ix_nw + 1
        iy_ne = iy_nw
        ix_sw = ix_nw
        iy_sw = iy_nw + 1
        ix_se = ix_nw + 1
        iy_se = iy_nw + 1

    nw = (ix_se - ix) * (iy_se - iy)
    ne = (ix - ix_sw) * (iy_sw - iy)
    sw = (ix_ne - ix) * (iy - iy_ne)
    se = (ix - ix_nw) * (iy - iy_nw)

    with torch.no_grad():
        torch.clamp(ix_nw, 0, IW - 1, out=ix_nw)
        torch.clamp(iy_nw, 0, IH - 1, out=iy_nw)

        torch.clamp(ix_ne, 0, IW - 1, out=ix_ne)
        torch.clamp(iy_ne, 0, IH - 1, out=iy_ne)

        torch.clamp(ix_sw, 0, IW - 1, out=ix_sw)
        torch.clamp(iy_sw, 0, IH - 1, out=iy_sw)

        torch.clamp(ix_se, 0, IW - 1, out=ix_se)
        torch.clamp(iy_se, 0, IH - 1, out=iy_se)

    image = image.view(N, C, IH * IW)

    nw_val = torch.gather(image, 2, (iy_nw * IW + ix_nw).long().view(N, 1, H * W).repeat(1, C, 1))
    ne_val = torch.gather(image, 2, (iy_ne * IW + ix_ne).long().view(N, 1, H * W).repeat(1, C, 1))
    sw_val = torch.gather(image, 2, (iy_sw * IW + ix_sw).long().view(N, 1, H * W).repeat(1, C, 1))
    se_val = torch.gather(image, 2, (iy_se * IW + ix_se).long().view(N, 1, H * W).repeat(1, C, 1))

    out_val = (
        nw_val.view(N, C, H, W) * nw.view(N, 1, H, W)
        + ne_val.view(N, C, H, W) * ne.view(N, 1, H, W)
        + sw_val.view(N, C, H, W) * sw.view(N, 1, H, W)
        + se_val.view(N, C, H, W) * se.view(N, 1, H, W)
    )

    return out_val


def bboxes_to_mask(bboxes, image_shape, is_normalized=True):
    """
    bboxes: (N, 4) tensor with (row_min, col_min, row_max, col_max)
    image_shape: (H, W) tuple
    returns: (N, H, W) binary mask tensor
    """
    N = bboxes.shape[0]
    H, W = image_shape
    device = bboxes.device

    # Create coordinate grids
    rows = torch.arange(H, device=device).view(1, H, 1)
    cols = torch.arange(W, device=device).view(1, 1, W)

    if is_normalized:
        rows = rows / H
        cols = cols / W

    # Expand bbox dims to (N, 1, 1)
    # col_min = bboxes[:, 0].view(N, 1, 1) * W
    # row_min = bboxes[:, 1].view(N, 1, 1) * H
    # col_max = bboxes[:, 2].view(N, 1, 1) * W
    # row_max = bboxes[:, 3].view(N, 1, 1) * H

    col_min = bboxes[:, 0].view(N, 1, 1)
    row_min = bboxes[:, 1].view(N, 1, 1)
    col_max = bboxes[:, 2].view(N, 1, 1)
    row_max = bboxes[:, 3].view(N, 1, 1)

    # Logical masks: (N, H, W)
    mask = (rows >= row_min) & (rows <= row_max) & (cols >= col_min) & (cols <= col_max)

    return mask


def bboxes_from_masks(masks):
    """
    bounding boxes from binary masks.
    Args:
        masks (torch.Tensor): (B, H, W), dtype=bool or uint8
    Returns:
        bboxes (torch.Tensor): (B, 4) in (x_min, y_min, x_max, y_max) format
    """
    B, H, W = masks.shape
    device = masks.device

    y_indices = torch.arange(H).view(1, H).to(device=device, non_blocking=True)
    x_indices = torch.arange(W).view(1, W).to(device=device, non_blocking=True)

    masks = masks.bool()

    y_mask = masks.any(dim=2)
    x_mask = masks.any(dim=1)

    y_min = torch.where(y_mask, y_indices.expand(B, H), H).min(dim=1).values
    y_max = torch.where(y_mask, y_indices.expand(B, H) + 1, -1).max(dim=1).values
    x_min = torch.where(x_mask, x_indices.expand(B, W), W).min(dim=1).values
    x_max = torch.where(x_mask, x_indices.expand(B, W) + 1, -1).max(dim=1).values

    y_min[y_min == H] = 0
    y_max[y_max == -1] = 0
    x_min[x_min == W] = 0
    x_max[x_max == -1] = 0

    bboxes = torch.stack([x_min, y_min, x_max, y_max], dim=1)
    return bboxes


def make_bboxes_square(bboxes, W):
    """
    Pads each bbox to make it square while keeping center and staying within image bounds.
    Args:
        bboxes (B, 4): (x1, y1, x2, y2)
        W (int): image width
    Returns:
        square_bboxes (B, 4): square bboxes (x1, y1, x2, y2)
    """
    device = bboxes.device
    B = bboxes.shape[0]

    bboxes = bboxes.view(B, 2, 2)
    wh = bboxes[:, 1] - bboxes[:, 0]
    bboxes = bboxes.view(B, 4)

    idle_size = torch.max(wh, dim=1, keepdim=True).values
    todo = idle_size - wh

    lefttop_offset = todo // 2
    rightbottom_offset = todo - lefttop_offset

    result = bboxes.clone()
    result[:, :2] -= lefttop_offset
    result[:, 2:] += rightbottom_offset

    return result


def jitter_bboxes(bboxes, H, W, jitter_ratio=0.7):
    device = bboxes.device
    x1, y1, x2, y2 = bboxes.unbind(1)
    size = torch.max((x2 - x1), (y2 - y1)).unsqueeze(1)

    rand = (torch.rand(len(bboxes), 4, device=device) * jitter_ratio * size).to(torch.int32)
    rand[:, [0, 1]] *= -1

    bboxes = bboxes + rand
    bboxes[:, [0, 2]].clamp_(0, W - 1)
    bboxes[:, [1, 3]].clamp_(0, H - 1)

    return bboxes


def jitter_boxes_within(
    boxes: torch.Tensor,
    containers: torch.Tensor,
    trans_frac: Union[float, Tuple[float, float]] = 0.2,
    scale_delta: Tuple[float, float] = (-0.2, 0.2),
    keep_aspect: bool = True,
    min_size: float = 1.0,
) -> torch.Tensor:
    assert boxes.ndim == 2 and boxes.size(-1) == 4, "boxes: (N,4)"
    if containers.ndim == 1:
        containers = containers.unsqueeze(0).expand_as(boxes)
    assert containers.shape == boxes.shape, "containers must be (N,4) or broadcastable"

    device = boxes.device
    boxes = boxes.to(torch.float32)
    containers = containers.to(torch.float32)

    bx1, by1, bx2, by2 = boxes.unbind(-1)
    cx1, cy1, cx2, cy2 = containers.unbind(-1)

    bw = (bx2 - bx1).clamp(min=1e-6)
    bh = (by2 - by1).clamp(min=1e-6)
    cx = (bx1 + bx2) * 0.5
    cy = (by1 + by2) * 0.5

    s_lo, s_hi = scale_delta
    if keep_aspect:
        s = 1.0 + torch.rand_like(bw) * (s_hi - s_lo) + s_lo
        sw = sh = s
    else:
        sw = 1.0 + torch.rand_like(bw) * (s_hi - s_lo) + s_lo
        sh = 1.0 + torch.rand_like(bh) * (s_hi - s_lo) + s_lo

    half_w_max = torch.min(cx - cx1, cx2 - cx)
    half_h_max = torch.min(cy - cy1, cy2 - cy)

    half_bw = bw * 0.5
    half_bh = bh * 0.5

    max_sw = (half_w_max / half_bw).clamp(min=0.0)
    max_sh = (half_h_max / half_bh).clamp(min=0.0)

    min_sw = (min_size * 0.5 / half_bw).clamp(max=1e6)
    min_sh = (min_size * 0.5 / half_bh).clamp(max=1e6)

    sw = sw.clamp(min=min_sw, max=max_sw).clamp(min=1e-6)
    sh = sh.clamp(min=min_sh, max=max_sh).clamp(min=1e-6)

    new_half_w = half_bw * sw
    new_half_h = half_bh * sh

    if isinstance(trans_frac, (float, int)):
        tx_frac = ty_frac = float(trans_frac)
    else:
        tx_frac, ty_frac = trans_frac

    req_dx = (torch.rand_like(bw) * 2 - 1.0) * (tx_frac * bw)
    req_dy = (torch.rand_like(bh) * 2 - 1.0) * (ty_frac * bh)

    dx_min = (cx1 + new_half_w) - cx
    dx_max = (cx2 - new_half_w) - cx
    dy_min = (cy1 + new_half_h) - cy
    dy_max = (cy2 - new_half_h) - cy

    dx = req_dx.clamp(min=dx_min, max=dx_max)
    dy = req_dy.clamp(min=dy_min, max=dy_max)

    new_cx = cx + dx
    new_cy = cy + dy

    x1 = new_cx - new_half_w
    y1 = new_cy - new_half_h
    x2 = new_cx + new_half_w
    y2 = new_cy + new_half_h

    x1 = torch.max(x1, cx1)
    y1 = torch.max(y1, cy1)
    x2 = torch.min(x2, cx2)
    y2 = torch.min(y2, cy2)

    return torch.stack([x1, y1, x2, y2], dim=-1).to(device)


def expand_bboxes(bboxes, H, W, jitter_ratio=0.5):
    device = bboxes.device
    bboxes = bboxes.view(-1, 2, 2)
    size = bboxes[:, 1] - bboxes[:, 0]

    rand = (torch.rand(len(bboxes), 1, device=device) * jitter_ratio * size).to(torch.int32)
    lefttop = rand // 2
    rightbottom = rand - lefttop

    bboxes = bboxes.view(-1, 4)
    bboxes[:, [0, 1]] -= lefttop
    bboxes[:, [2, 3]] += rightbottom

    return bboxes


def jitter_bboxes_abs(bboxes, H, W, jitter_px=100):
    """
    Randomly jitter bounding boxes within a fixed pixel range.
    Args:
        bboxes: (B, 4) in (x1, y1, x2, y2)
        H, W: image size
        jitter_px: int, max pixels to jitter each side
    Returns:
        jittered bboxes: (B, 4)
    """
    device = bboxes.device
    B = bboxes.shape[0]

    # One call for all expansion values
    expansion = torch.randint(0, jitter_px + 1, (B, 4), device=device, dtype=torch.int16)

    x1 = (bboxes[:, 0] - expansion[:, 0]).clamp(0, W - 1)
    y1 = (bboxes[:, 1] - expansion[:, 1]).clamp(0, H - 1)
    x2 = (bboxes[:, 2] + expansion[:, 2]).clamp(0, W - 1)
    y2 = (bboxes[:, 3] + expansion[:, 3]).clamp(0, H - 1)

    return torch.stack((x1, y1, x2, y2), dim=1)


def crop_and_resize_roi_align(objects, bboxes, jitter_ratio=0.7, pad_value=0.0):
    """
    Ultra-fast crop and resize using torchvision.ops.roi_align (GPU accelerated).

    Args:
        objects (Tensor): (B, 3, H, W)
        bboxes (Tensor): (B, 4), (y_min, x_min, y_max, x_max), int
        output_size (int): output image size (default: 1024)

    Returns:
        Tensor: (B, 3, output_size, output_size)
    """
    B, _, H, W = objects.shape
    device = objects.device
    # bboxes = jitter_bboxes(bboxes, H, W, jitter_ratio=jitter_ratio)
    bboxes = make_bboxes_square(bboxes, W)
    # bboxes = bboxes.float().clamp(min=0)

    topleft = bboxes[:, :2].min(dim=0).values.abs()
    bottomright = bboxes[:, 2:].max(dim=0).values.abs()
    objects = F.pad(
        objects, (topleft[0], bottomright[0] - W, topleft[1], bottomright[1] - H), value=pad_value
    )
    bboxes[:, 0] += topleft[0]
    bboxes[:, 1] += topleft[1]
    bboxes[:, 2] += topleft[0]
    bboxes[:, 3] += topleft[1]

    # Add batch indices
    roi_boxes = torch.cat([torch.arange(B, device=device).view(-1, 1).float(), bboxes], dim=1)

    # roi_align: input (N, C, H, W), rois (B, 5), output: (B, C, output_size, output_size)
    cropped = ops.roi_align(
        input=objects,
        boxes=roi_boxes,
        output_size=(H, W),
        spatial_scale=1.0,
        sampling_ratio=-1,
        aligned=False,
    )

    return cropped


def crop_and_resize(objects, bboxes, jitter_ratio=0.7, pad_value=0.0):
    """
    Ultra-fast crop and resize using torchvision.ops.roi_align (GPU accelerated).

    Args:
        objects (Tensor): (B, 3, H, W)
        bboxes (Tensor): (B, 4, 2), top-left, top-right, bottom-right and bottom-left.
        output_size (int): output image size (default: 1024)

    Returns:
        Tensor: (B, 3, output_size, output_size)
    """
    _, _, H, W = objects.shape

    # bboxes = jitter_bboxes(bboxes, H, W, jitter_ratio=jitter_ratio)
    bboxes = expand_bboxes(bboxes, H, W, jitter_ratio=jitter_ratio)
    bboxes = make_bboxes_square(bboxes, W)

    lefttop_offset = bboxes[:, :2].min(dim=0).values.clamp(max=0).abs()
    rightbottom_offset = bboxes[:, 2:].max(dim=0).values
    rightbottom_offset[0] = (rightbottom_offset[0] - W).clamp(min=0)
    rightbottom_offset[1] = (rightbottom_offset[1] - H).clamp(min=0)

    objects_padded = F.pad(
        objects,
        (lefttop_offset[0], rightbottom_offset[0], lefttop_offset[1], rightbottom_offset[1]),
        value=pad_value,
    )  # increase the canvas size
    bboxes[:, 0] += lefttop_offset[0]
    bboxes[:, 1] += lefttop_offset[1]
    bboxes[:, 2] += lefttop_offset[0]
    bboxes[:, 3] += lefttop_offset[1]

    bbox_w = bboxes[:, 2] - bboxes[:, 0] + 1
    bbox_h = bboxes[:, 3] - bboxes[:, 1] + 1
    bboxes = kornia.geometry.bbox.bbox_generator(bboxes[:, 0], bboxes[:, 1], bbox_w, bbox_h)

    cropped = objects.clone()
    valid = bbox_w > 1
    cropped[valid] = kornia.geometry.transform.crop_and_resize(
        objects_padded[valid], bboxes[valid], (H, W)
    )

    return cropped


@torch.no_grad()
def soft_falloff_distance(
    mask: torch.Tensor, rim_px: float = 8.0, gamma: float = 1.0, blur_sigma: float = 0.0
) -> torch.Tensor:
    device = mask.device
    B, _, H, W = mask.shape

    bin_mask = (mask > 0.5).to(mask.dtype)

    y, x = torch.meshgrid(
        torch.arange(H, device=device), torch.arange(W, device=device), indexing="ij"
    )
    grid = torch.stack([x, y], dim=0).float()  # (2,H,W)
    grid = grid.unsqueeze(0).expand(B, -1, -1, -1)  # (B,2,H,W)

    bg = bin_mask <= 0.5
    inv = torch.full((B, 2, H, W), -1.0, device=device)
    nearest = torch.where(bg.expand(-1, 2, -1, -1), grid, inv)  # (B,2,H,W)
    best_d2 = torch.where(
        bg,
        torch.zeros((B, 1, H, W), device=device),
        torch.full((B, 1, H, W), float("inf"), device=device),
    )

    # --- Jump Flooding Algorithm (JFA) ---
    def shift_pad(x, dy, dx):
        B_, C_, H_, W_ = x.shape
        pad_top, pad_bottom = max(0, dy), max(0, -dy)
        pad_left, pad_right = max(0, dx), max(0, -dx)
        x_pad = F.pad(x, (pad_left, pad_right, pad_top, pad_bottom))
        y0 = pad_top - dy
        x0 = pad_left - dx
        return x_pad[:, :, y0 : y0 + H_, x0 : x0 + W_]

    max_len = max(H, W)
    steps = [2**k for k in range(ceil(log2(max_len)), -1, -1)]  # ... 4,2,1
    dirs = [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)]

    for s in steps:
        for dy, dx in dirs:
            cand = shift_pad(nearest, dy * s, dx * s)  # (B,2,H,W)
            valid = (cand[:, :1] >= 0) & (cand[:, 1:] >= 0)
            if not valid.any():
                continue

            dx2 = (grid[:, :1] - cand[:, :1]) ** 2
            dy2 = (grid[:, 1:] - cand[:, 1:]) ** 2
            cand_d2 = dx2 + dy2
            cand_d2 = torch.where(valid, cand_d2, torch.full_like(cand_d2, float("inf")))

            upd = cand_d2 < best_d2
            best_d2 = torch.where(upd, cand_d2, best_d2)
            nearest = torch.where(upd.expand(-1, 2, -1, -1), cand, nearest)

    # --- inside distance ---
    inside_d = torch.sqrt(best_d2 + 1e-8) * bin_mask  # (B,1,H,W)

    # --- inward falloff ---
    #    distance=0 → 0,  distance=rim_px → 1
    rim_px = rim_px.clamp_max(inside_d.amax(dim=(-2, -1), keepdim=True)).clamp(min=1e-6)
    soft = torch.clamp(inside_d / rim_px, 0.0, 1.0)

    soft = soft**gamma
    soft = soft * bin_mask

    if blur_sigma > 0:
        k = max(3, 2 * int(3.0 * blur_sigma) + 1)
        soft = kornia.filters.gaussian_blur2d(soft, (k, k), (blur_sigma, blur_sigma))
        soft = torch.clamp(soft, 0.0, 1.0) * bin_mask

    return soft


@torch.no_grad()
def random_expanded_square_bboxes_vec(
    bboxes: torch.Tensor, H: int, expand_scale=(1.0, 1.8), no_konira_bbox=False
):
    """
    Expand bbox within the image boundary
    Args:
        bboxes: (B,4) [x1,y1,x2,y2]
        H: height
    Returns:
        square_boxes: (B,4) [sx1,sy1,sx2,sy2]
    """
    device = bboxes.device
    B = bboxes.shape[0]

    # (B,2): p0=(x1,y1), p1=(x2,y2)
    bb = bboxes.to(device)
    p0 = bb[:, 0:2]
    p1 = bb[:, 2:4]

    wh = (p1 - p0).clamp_min(1)  # (B,2)
    cxcy = (p0 + p1) / 2  # (B,2)

    long_side = wh.max(dim=1).values  # (B,)
    s = torch.empty(B, device=device).uniform_(*expand_scale)
    side = (long_side * s).clamp(max=H)  # (B,)
    side2 = side.unsqueeze(-1)  # (B,1)

    img_lo = torch.zeros(B, 2, device=device)  # (B,2)
    img_hi = (H - side).clamp_min(0).unsqueeze(-1).expand(-1, 2)  # (B,2)

    fit_lo = (p1 - side2).clamp_min(0)  # (B,2)
    fit_hi = torch.minimum(p0, img_hi)  # (B,2)  (= p0.clamp_max(S-side))

    lo = torch.maximum(img_lo, fit_lo)  # (B,2)
    hi = torch.minimum(img_hi, fit_hi)  # (B,2)

    has_range = (hi - lo) >= 1  # (B,2)

    mid = cxcy - side2 / 2  # (B,2)
    mid = torch.minimum(torch.maximum(mid, img_lo), img_hi)  # clamp to [0, S-side]

    r = torch.rand(B, 2, device=device)
    rnd = lo + r * (hi - lo)  # (B,2)
    rnd = torch.where(has_range, rnd, mid)  # (B,2)

    tl = rnd  # (B,2)
    br = torch.minimum(tl + side2, torch.full_like(tl, H))  # (B,2)

    bboxes = torch.cat([tl, br], dim=1).clamp(max=H)  # (B,4)
    bbox_w = bboxes[:, 2] - bboxes[:, 0]
    bbox_h = bboxes[:, 3] - bboxes[:, 1]
    if no_konira_bbox:
        return bboxes
    bboxes = kornia.geometry.bbox.bbox_generator(bboxes[:, 0], bboxes[:, 1], bbox_w, bbox_h)
    return bboxes


def bbox_with_aspect_containing(
    boxes: torch.Tensor,  # (N,4) xyxy
    image_wh: torch.Tensor,  # (N,2) or (2,) [H,W]
    aspect: Union[float, torch.Tensor],  # scalar or (N,), target W/H > 0
    s_min: Union[float, torch.Tensor] = 1.0,  # scalar or (N,)
    s_max: Union[float, torch.Tensor] = float("inf"),  # scalar or (N,)
    margin: int = 10,
) -> torch.Tensor:
    """
    Build per-example rectangles of fixed aspect (W/H) that:
      - fully contain each input box,
      - are scaled by a sampled factor relative to the *minimal* aspect-respecting container,
      - are placed at a random feasible location, preferring to stay inside the image,
      - if overflow is unavoidable, allow overflow on *only one axis*, centering the image
        along that overflowing axis as much as possible (equal margins when feasible).

    Returns:
      rects: (N,4) tensor [x1,y1,x2,y2] (long)
    """
    assert boxes.ndim == 2 and boxes.size(-1) == 4, "boxes shape must be (N,4)"
    if image_wh.ndim == 1:
        image_wh = image_wh.unsqueeze(0).expand(boxes.size(0), -1)
    assert image_wh.shape == (boxes.size(0), 2), "image_hw must be (N,2) or (2,)"

    N = boxes.size(0)
    device = boxes.device
    dtype = torch.float32

    # Inputs
    boxes = boxes.to(dtype)

    # apply margin
    boxes[..., :2] = (boxes[..., :2] - margin).clamp(min=0)
    boxes[..., 2:] = (boxes[..., 2:] + margin).clamp(max=image_wh)

    W_img, H_img = image_wh[:, 0].to(dtype), image_wh[:, 1].to(dtype)
    x1, y1, x2, y2 = boxes.unbind(-1)
    bw = (x2 - x1).clamp(min=0)
    bh = (y2 - y1).clamp(min=0)

    # Aspect (W/H)
    if not torch.is_tensor(aspect):
        aspect = torch.tensor(aspect, device=device, dtype=dtype)
    if aspect.ndim == 0:
        aspect = aspect.repeat(N)
    aspect = aspect.to(device=device, dtype=dtype).clamp(min=torch.finfo(dtype).eps)

    # Minimal aspect-respecting container sizes for each box
    # If box is "narrower" than target aspect, width grows; else height grows.
    box_ratio = (bw / bh).clamp(min=torch.finfo(dtype).eps)
    grow_w = box_ratio <= aspect  # need width = aspect * bh
    base_w = torch.where(grow_w, aspect * bh, bw)
    base_h = torch.where(grow_w, bh, bw / aspect)

    # Scale sampling
    if not torch.is_tensor(s_min):
        s_min = torch.tensor([s_min], device=device, dtype=dtype).expand(N)
    elif len(s_min.shape) == 1:
        s_min = s_min.to(device=device, dtype=dtype).expand(N)
    else:
        s_min = s_min.to(device=device, dtype=dtype)

    if not torch.is_tensor(s_max):
        s_max = torch.tensor([s_max], device=device, dtype=dtype).expand(N)
    elif len(s_max.shape) == 1:
        s_max = s_max.to(device=device, dtype=dtype).expand(N)
    else:
        s_max = s_max.to(device=device, dtype=dtype)

    # --- Enforce "at most one axis overflow" by capping s if needed ---
    # If both Wt>W_img and Ht>H_img, shrink s so that at least one fits.
    # Compute per-axis max scales that still fit
    with torch.no_grad():
        # Avoid division-by-zero for base_w/h==0 -> if box degenerate, keep tiny eps
        eps = torch.finfo(dtype).eps
        s_cap_w = torch.where(base_w > eps, W_img / base_w, torch.full_like(W_img, float("inf")))
        s_cap_h = torch.where(base_h > eps, H_img / base_h, torch.full_like(H_img, float("inf")))
        # We want s' <= max(s_cap_w, s_cap_h) so that (Wt<=W or Ht<=H) holds
        s_max = torch.minimum(s_max, torch.maximum(s_cap_w, s_cap_h))
    s_min = torch.minimum(s_min, s_max)

    # Random sample s in [s_min, s_max]
    u = torch.rand(N, device=device, dtype=dtype)
    s = (s_min + u * (s_max - s_min)).clamp(min=1.0)  # at least the minimal container

    # Recompute sizes after possible cap
    Wt = base_w * s
    Ht = base_h * s

    # --- Feasible center ranges to CONTAIN the original box ---
    # For a given (Wt,Ht), centers that contain [x1,x2] must satisfy:
    #   cx in [x2 - Wt/2, x1 + Wt/2], cy in [y2 - Ht/2, y1 + Ht/2]
    cx_min_contain = x2 - 0.5 * Wt
    cx_max_contain = x1 + 0.5 * Wt
    cy_min_contain = y2 - 0.5 * Ht
    cy_max_contain = y1 + 0.5 * Ht

    # Centers that keep the rect *inside image*:
    cx_min_in = 0.5 * Wt
    cx_max_in = W_img - 0.5 * Wt
    cy_min_in = 0.5 * Ht
    cy_max_in = H_img - 0.5 * Ht

    # Intersections (feasible to be inside image *and* contain the box)
    cx_lo = torch.maximum(cx_min_contain, cx_min_in)
    cx_hi = torch.minimum(cx_max_contain, cx_max_in)
    cy_lo = torch.maximum(cy_min_contain, cy_min_in)
    cy_hi = torch.minimum(cy_max_contain, cy_max_in)

    has_x_inside = cx_hi >= cx_lo
    has_y_inside = cy_hi >= cy_lo

    # Random centers when feasible; otherwise choose best-effort centers:
    # - If axis feasible: uniform in [lo,hi]
    # - If axis infeasible (must overflow): pick the point in [contain_interval] closest to image center,
    #   i.e., project (W_img/2 or H_img/2) onto [min_contain, max_contain].
    def _rand_in(lo, hi):
        r = torch.rand_like(lo)
        return lo + r * (hi - lo)

    cx = torch.empty_like(Wt)
    cy = torch.empty_like(Ht)

    # X axis
    cx_inside = _rand_in(cx_lo, cx_hi)
    # If infeasible on X, project image center onto contain interval (balances left/right margins as much as possible)
    img_cx = 0.5 * W_img
    cx_contain_mid = torch.clamp(img_cx, min=cx_min_contain, max=cx_max_contain)
    cx = torch.where(has_x_inside, cx_inside, cx_contain_mid)

    # Y axis
    cy_inside = _rand_in(cy_lo, cy_hi)
    img_cy = 0.5 * H_img
    cy_contain_mid = torch.clamp(img_cy, min=cy_min_contain, max=cy_max_contain)
    cy = torch.where(has_y_inside, cy_inside, cy_contain_mid)

    # If both axes ended up infeasible (extreme case: the original box itself is larger than image
    # in both axes or aspect forces huge growth), we have to break the "one-axis overflow" rule.
    # We still return a valid container centered as above.
    # Otherwise, placement above guarantees:
    #  - If inside feasible, we’re inside.
    #  - If not, only the infeasible axis will overflow, with margins as equal as possible.

    # Convert centers+sizes -> xyxy
    L = cx - 0.5 * Wt
    T = cy - 0.5 * Ht
    R = cx + 0.5 * Wt
    B = cy + 0.5 * Ht

    rects = torch.stack([L, T, R, B], dim=-1).round().to(torch.long)
    return rects


def resized_content_bbox(
    bboxes: torch.Tensor,  # (N,4) xyxy in original coords (x2> x1, y2>y1 assumed)
    image_wh: torch.Tensor,  # (N,2) or (2,) [H,W]
    out_wh: torch.Tensor,  # (N,2) or (2,) [nh,nw]
    eps: float = 1e-6,
):
    """
    Returns:
      content_boxes: (N,4) float xyxy in the resized crop coords (0..nw, 0..nh)
      valid:         (N,) bool  — True if bbox intersects the image (non-empty content)
    """
    assert bboxes.ndim == 2 and bboxes.size(-1) == 4, "bboxes shape must be (N,4)"
    N = bboxes.size(0)

    if image_wh.ndim == 1:
        image_wh = image_wh.unsqueeze(0).expand(N, -1)
    if out_wh.ndim == 1:
        out_wh = out_wh.unsqueeze(0).expand(N, -1)
    assert image_wh.shape == (N, 2)
    assert out_wh.shape == (N, 2)

    bboxes = bboxes.to(torch.float32)
    W, H = image_wh[:, 0].to(torch.float32), image_wh[:, 1].to(torch.float32)
    nw, nh = out_wh[:, 0].to(torch.float32), out_wh[:, 1].to(torch.float32)

    x1, y1, x2, y2 = bboxes.unbind(-1)

    # Crop size (in original coords)
    crop_w = (x2 - x1).clamp_min(eps)
    crop_h = (y2 - y1).clamp_min(eps)

    # Scale factors to resized crop
    sx = nw / crop_w
    sy = nh / crop_h

    # Intersection of bbox with image [0,W]x[0,H] in original coords
    ix1 = x1.clamp_min(0.0).clamp_max(W)
    iy1 = y1.clamp_min(0.0).clamp_max(H)
    ix2 = x2.clamp_min(0.0).clamp_max(W)
    iy2 = y2.clamp_min(0.0).clamp_max(H)

    # Valid if intersection is non-empty in exclusive sense
    valid = (ix2 > ix1) & (iy2 > iy1)

    # Intersection region relative to the crop's top-left (x1,y1)
    rx1 = ix1 - x1
    ry1 = iy1 - y1
    rx2 = ix2 - x1
    ry2 = iy2 - y1

    # Map to resized-crop coordinates
    cx1 = rx1 * sx
    cy1 = ry1 * sy
    cx2 = rx2 * sx
    cy2 = ry2 * sy

    content_boxes = torch.stack([cx1, cy1, cx2, cy2], dim=-1)

    # For non-overlap, you may set zeros (optional)
    if (~valid).any():
        content_boxes[~valid] = 0.0

    return content_boxes, valid


def expand_image_mask(image, mask, ratio=1.4, pad_value_image=255, pad_value_mask=0):
    is_hwc = False
    is_hw = False
    if image.ndim == 3 and image.shape[-1] in [1, 3, 4]:
        is_hwc = True
        image = image.permute(2, 0, 1)  # HWC to CHW
    if mask.ndim == 2:
        is_hw = True
        mask = mask.unsqueeze(0)  # HW to 1HW

    _, h, w = image.shape
    H, W = int(h * ratio), int(w * ratio)

    h1 = (H - h) // 2
    h2 = H - h - h1
    w1 = (W - w) // 2
    w2 = W - w - w1

    # Pad image: (left, right, top, bottom)
    image = F.pad(image, pad=(w1, w2, h1, h2), mode="constant", value=pad_value_image)

    # Pad mask
    mask = F.pad(mask, pad=(w1, w2, h1, h2), mode="constant", value=pad_value_mask)

    if is_hwc:
        image = image.permute(1, 2, 0)  # CHW to HWC
    if is_hw:
        mask = mask.squeeze(0)  # 1HW to HW
    return image, mask
