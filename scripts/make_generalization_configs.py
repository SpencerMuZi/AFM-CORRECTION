"""Prespecified geometry controls/ablations; never rewrite existing configs."""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VARIANTS = ("baseline", "geometry", "aug", "regularized", "robust", "frozen", "lora")
SEEDS = (20261104, 20261105, 20261106)


def make_config(variant, stage, seed):
    robust = variant in ("aug", "robust", "frozen", "lora")
    regularized = variant in ("regularized", "robust", "frozen", "lora")
    steps = {"overfit": 200, "pilot": 2500, "lomo": 2500, "formal": 20000}[stage]
    mode = variant if variant in ("frozen", "lora") else "numeric"
    vl = mode != "numeric"
    if vl:
        steps = {"overfit": 200, "pilot": 1000, "lomo": 1000, "formal": 2500}[stage]
    return dict(
        model=dict(architecture="geometry_v1", mode=mode, channels=24, dim=64,
                   radius=8 if variant == "baseline" else 24,
                   encoder="context" if variant == "baseline" else "row",
                   matching="learned" if variant == "baseline" else "hybrid",
                   freeze_geometry=vl, context_bound_px=2.,
                   model_id="Qwen/Qwen3-VL-4B-Instruct",
                   revision="ebb281ec70b05090aa6165b016eac8ec08e71b17", local_files_only=True,
                   image_height=192, image_width=384, rank=8),
        training=dict(seed=seed, steps=steps, micro_batch=1 if vl or stage == "overfit" else 4,
                      accumulation=1 if stage == "overfit" else (8 if vl else 2), workers=2, precision="bf16",
                      head_lr=1e-4 if vl else 3e-4, adapter_lr=2e-5, weight_decay=1e-4,
                      warmup_steps=200, eval_every=50 if stage == "overfit" else 500,
                      save_every=50 if stage == "overfit" else 500, log_every=10,
                      overfit_count=8 if stage == "overfit" else 0,
                      augmentation=dict(enabled=robust, texture_probability=.5,
                                        natural_bend_probability=.35)),
        loss=dict(difference=.5, image=.2, gradient=.1, multiscale=.2 if regularized else 0.),
        regularization=dict(identity=.05 if regularized else 0.,
                            equivariance=.05 if regularized else 0.,
                            counterfactual=.2 if regularized else 0., every=4,
                            start_after=0 if vl else 500),
        selection=dict(identity_weight=.5),
        protocol=dict(stage=stage, variant=variant,
                      heldout_train_families=["curved_lines", "particles"] if stage == "lomo" else [],
                      primary_samples=steps * (1 if stage == "overfit" else 8),
                      description="New online seed namespace, same controls; no held-out test templates/drift kinds"))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path, default=ROOT / "configs/generalization_v3")
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    count = 0
    for stage in ("overfit", "pilot", "lomo", "formal"):
        for seed in SEEDS:
            for variant in VARIANTS:
                path = args.output / f"{stage}_{variant}_seed{seed}.json"
                value = make_config(variant, stage, seed)
                if path.exists() and json.loads(path.read_text()) != value:
                    raise FileExistsError(f"Refusing to rewrite {path}")
                path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
                count += 1
    print(f"Prepared {count} configurations in {args.output}")


if __name__ == "__main__":
    main()
