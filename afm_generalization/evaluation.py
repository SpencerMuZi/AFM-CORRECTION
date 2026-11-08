"""Legacy metrics plus motion-amplitude diagnostics from the same forwards."""
import numpy as np

from afm_exp.objectives import evaluate_loader as legacy_evaluate_loader


def evaluate_loader(model, loader, device, include_identity=False, predictions=None):
    motion = []

    def record(_module, _args, output):
        p = output[-1].detach().float().cpu()
        motion.extend(p.abs().mean(1).tolist())
        if predictions is not None:
            predictions.extend(p.numpy())

    handle = model.register_forward_hook(record)
    try:
        report = legacy_evaluate_loader(model, loader, device, include_identity)
    finally:
        handle.remove()
    # Model calls alternate primary/identity batches when identity is enabled.
    # Default eval batch is 1. Recover primary entries for arbitrary batch sizes.
    if include_identity:
        batch_size = loader.batch_size
        primary, offset = [], 0
        for begin in range(0, len(report["samples"]), batch_size):
            count = min(batch_size, len(report["samples"]) - begin)
            primary.extend(motion[offset:offset+count])
            offset += 2 * count
        motion = primary
        if predictions is not None:
            primary, offset = [], 0
            for begin in range(0, len(report["samples"]), batch_size):
                count = min(batch_size, len(report["samples"]) - begin)
                primary.extend(predictions[offset:offset+count])
                offset += 2 * count
            predictions[:] = primary
    if len(motion) != len(report["samples"]):
        raise ValueError("Prediction/metric order mismatch")
    for sample, amplitude in zip(report["samples"], motion):
        sample["predicted_mean_abs_dx_px"] = amplitude
    for family, group in report["by_family"].items():
        samples = [s for s in report["samples"] if s["family"] == family]
        group["predicted_mean_abs_dx_px"] = float(np.mean([s["predicted_mean_abs_dx_px"] for s in samples]))
    groups = list(report["by_family"].values())
    gt = float(np.mean([g["no_correction_dx_mae_px"] for g in groups]))
    amplitude = float(np.mean([g["predicted_mean_abs_dx_px"] for g in groups]))
    report["macro_predicted_mean_abs_dx_px"] = amplitude
    report["macro_gt_mean_abs_dx_px"] = gt
    report["predicted_to_gt_amplitude_ratio"] = amplitude / gt if gt > 1e-6 else None
    report["dx_improvement_vs_no_correction_pct"] = 100 * (1 - report["macro_dx_mae_px"] / gt) if gt > 1e-6 else None
    return report
