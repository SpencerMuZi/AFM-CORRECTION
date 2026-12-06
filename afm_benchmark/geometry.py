import torch
from torch.nn import functional as F


def warp_rows(raw, dx):
    """Output(y,x)=raw(y,x+dx[y]), FP32, fixed border extension."""
    raw, dx = raw.float(), dx.float()
    b, _, h, w = raw.shape
    x = torch.arange(w, device=raw.device, dtype=torch.float32)[None, None, :]
    y = torch.linspace(-1, 1, h, device=raw.device)[None, :, None].expand(b, h, w)
    gx = (x + dx[:, :, None]).expand(b, h, w) * (2 / (w - 1)) - 1
    return F.grid_sample(raw, torch.stack((gx, y), -1), mode='bilinear',
                         padding_mode='border', align_corners=True)


def center(dx):
    return dx.float() - dx.float().mean(-1, keepdim=True)


def normalize(raw):
    scale = raw.float().flatten(1).std(1, unbiased=False).clamp_min(1.)[:, None, None, None]
    return (raw.float() - raw.float().mean((2, 3), keepdim=True)) / scale, scale


def masked_mean(value, mask):
    return (value * mask).flatten(1).sum(1) / mask.flatten(1).sum(1).clamp_min(1)


def remove_row_means(image):
    return image - image.mean(-1, keepdim=True)


def loss_terms(raw, target, gt_dx, pred_dx, mask, pitch, level_rows=False):
    _, scale = normalize(raw)
    corrected = warp_rows(raw, pred_dx)
    if level_rows:
        corrected, target = remove_row_means(corrected), remove_row_means(target)
    displacement = (pred_dx.float() - gt_dx.float()) * pitch[:, :1]
    l_dx = displacement.abs().mean() / 10
    l_delta = (displacement[:, 1:] - displacement[:, :-1]).abs().mean() / 10
    difference = (corrected - target.float()) / scale
    charb = lambda x: (x.square() + 1e-6).sqrt()
    l_image = masked_mean(charb(difference), mask).mean()
    gx = difference[:, :, :, 1:] - difference[:, :, :, :-1]
    gy = difference[:, :, 1:, :] - difference[:, :, :-1, :]
    mx = mask[:, :, :, 1:] & mask[:, :, :, :-1]
    my = mask[:, :, 1:, :] & mask[:, :, :-1, :]
    l_gradient = (masked_mean(charb(gx), mx).mean() + masked_mean(charb(gy), my).mean()) / 2
    total = l_dx + .5 * l_delta + .2 * l_image + .1 * l_gradient
    return total, dict(dx=l_dx, delta=l_delta, image=l_image, gradient=l_gradient)
