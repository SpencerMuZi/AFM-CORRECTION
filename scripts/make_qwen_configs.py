"""Generate a prespecified paired experiment matrix, without launching training."""
import argparse
import json
from pathlib import Path


def make_config(mode, stage, seed):
    budgets = {"overfit": (200, 50), "pilot": (1000, 250), "formal": (20000, 500)}
    steps, interval = budgets[stage]
    return {
        "model": dict(mode=mode, model_id="Qwen/Qwen3-VL-4B-Instruct",
                      revision="ebb281ec70b05090aa6165b016eac8ec08e71b17", local_files_only=True,
                      image_height=192, image_width=384, dim=128, channels=24, radius=16, rank=8),
        "training": dict(seed=seed, steps=steps, micro_batch=1, accumulation=8, workers=2,
                         precision="bf16", head_lr=1e-4, adapter_lr=2e-5, weight_decay=1e-4,
                         warmup_steps=500, eval_every=interval, save_every=interval, log_every=10,
                         overfit_count=8 if stage == "overfit" else 0,
                         augmentation={"enabled": False}),
        "loss": dict(difference=.5, image=.2, gradient=.1),
        "regularization": dict(identity=0., equivariance=0., every=2),
        "selection": dict(identity_weight=.5),
        "protocol": dict(stage=stage, primary_samples=steps * 8,
                         description="same online samples/loss/selection; no held-out morphology/drift in training")}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path, default=Path(__file__).resolve().parents[1] / "configs/qwen")
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    count = 0
    for stage in ("overfit", "pilot", "formal"):
        for mode in ("numeric", "frozen", "lora", "frozen4bit", "qlora"):
            for seed in ((20261104, 20261105, 20261106) if stage == "formal" else (20261104,)):
                path = args.output / f"{stage}_{mode}_seed{seed}.json"
                content = json.dumps(make_config(mode, stage, seed), indent=2) + "\n"
                if path.exists() and path.read_text() != content:
                    raise FileExistsError(f"Refuse to overwrite edited config {path}")
                path.write_text(content)
                count += 1
    print(f"{count} prespecified configs in {args.output}")


if __name__ == "__main__":
    main()
