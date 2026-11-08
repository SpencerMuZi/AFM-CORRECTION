"""Explicit unit-weight single-stage supervision (no inherited 0.3 factor)."""
import torch
from torch.nn import functional as F
from afm_exp.model import warp_rows
from afm_exp.objectives import identity_input, masked_mean


def supervised_loss(pred, batch, weights):
    pred, target = pred.float(), batch["dx"].float()
    curve = F.smooth_l1_loss(pred, target, beta=.5)
    difference = F.smooth_l1_loss(pred.diff(dim=1), target.diff(dim=1), beta=.1)
    corrected = warp_rows(batch["geometry_raw"], pred)
    scale = batch["clean"].flatten(1).std(1).clamp_min(1.)[:, None, None, None]
    residual = (corrected - batch["clean"]) / scale
    mask = batch["valid_mask"]
    image = masked_mean(residual.abs(), mask)
    gx = masked_mean(residual.diff(dim=3).abs(), mask[:, :, :, 1:] & mask[:, :, :, :-1])
    gy = masked_mean(residual.diff(dim=2).abs(), mask[:, :, 1:, :] & mask[:, :, :-1, :])
    gradient = (gx + gy) / 2
    loss = curve + weights["difference"] * difference + weights["image"] * image + weights["gradient"] * gradient
    return loss, {k: float(v.detach()) for k, v in dict(curve=curve, difference=difference, image=image, gradient=gradient).items()}


def auxiliary_losses(model, pred, batch, weights):
    # Yield each graph separately, so the trainer can backward before another
    # expensive VLM forward. Detach the equivariance teacher as in Exp1.
    if weights.get("identity", 0):
        prediction = model(identity_input(batch))[-1]
        loss = F.smooth_l1_loss(prediction, torch.zeros_like(prediction), beta=.5)
        yield "identity", weights["identity"] * loss, float(loss.detach())
    if weights.get("equivariance", 0):
        reflected = model(-batch["raw"].flip(-1))[-1]
        loss = F.smooth_l1_loss(reflected, -pred.detach(), beta=.5)
        yield "equivariance", weights["equivariance"] * loss, float(loss.detach())
