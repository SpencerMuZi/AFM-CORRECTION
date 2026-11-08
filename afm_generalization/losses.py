"""Stage supervision, long-lag displacement and supervised counterfactual scans."""
import torch
from torch.nn import functional as F

from afm_exp.model import warp_rows
from afm_exp.objectives import identity_input
from afm_qwen.losses import supervised_loss


def supervised(estimates, batch, weights):
    last, parts = supervised_loss(estimates[-1], batch, weights)
    stage = sum(w * F.smooth_l1_loss(p.float(), batch["dx"], beta=.5)
                for w, p in zip((.3, .6), estimates[:-1]))
    multiscale = last.new_zeros(())
    for lag in (4, 16, 32):
        # Divide by sqrt(lag) so long lags do not dominate solely by scale.
        delta = (estimates[-1][:, lag:] - estimates[-1][:, :-lag]) / lag**.5
        target = (batch["dx"][:, lag:] - batch["dx"][:, :-lag]) / lag**.5
        multiscale = multiscale + F.smooth_l1_loss(delta, target, beta=.5) / 3
    parts.update(stage=float(stage.detach()), multiscale=float(multiscale.detach()))
    return last + stage + weights["multiscale"] * multiscale, parts


def auxiliary_losses(model, pred, batch, weights):
    if weights["identity"]:
        p = model(identity_input(batch))[-1]
        term = F.smooth_l1_loss(p, torch.zeros_like(p), beta=.5)
        yield "identity", weights["identity"] * term, float(term.detach())
    if weights["equivariance"]:
        p = model(-batch["raw"].flip(-1))[-1]
        term = F.smooth_l1_loss(p, -pred.detach(), beta=.5)
        yield "equivariance", weights["equivariance"] * term, float(term.detach())
    if weights["counterfactual"]:
        # Resimulate from CLEAN, not warp the already sampled raw a second time.
        # This avoids unequal interpolation blur and gives exact additive labels.
        b, h = batch["dx"].shape
        t = torch.linspace(0, 1, h, device=pred.device)[None, :]
        phase = torch.rand(b, 1, device=pred.device) * (2 * torch.pi)
        probe = torch.sin(2 * torch.pi * t + phase) + .35 * torch.sin(6 * torch.pi * t - phase)
        probe = probe - probe.mean(1, keepdim=True)
        amplitude = .5 + torch.rand(b, 1, device=pred.device) * 3.5
        probe = probe / probe.abs().amax(1, keepdim=True).clamp_min(1e-6) * amplitude
        target = batch["dx"] + probe
        noise = batch["raw"] - batch["geometry_raw"]
        other = warp_rows(batch["clean"], -target) + noise
        p = model(other)[-1]
        # Do not demand response to unobservable shifts on featureless rows.
        # GT clean is used only to weight a training loss, never as model input.
        energy = batch["clean"].diff(dim=-1).square().mean((1, 3)).sqrt()
        scale = batch["clean"].flatten(1).std(1).clamp_min(1.)[:, None]
        observable = (energy / scale > .002).float()

        def observed_huber(value, target):
            terms = F.smooth_l1_loss(value, target, beta=.5, reduction="none")
            return (terms * observable).sum() / observable.sum().clamp_min(1.)

        # Retain absolute supervision so an early near-zero teacher cannot
        # merely anchor the augmented scan to a biased primary prediction.
        term = .5 * observed_huber(p, target)
        term = term + .5 * observed_huber(p - pred.detach(), probe)
        yield "counterfactual", weights["counterfactual"] * term, float(term.detach())
