"""Compare equal effective batch 8 on fixed TRAIN inputs; no formal experiment."""
import argparse
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    import torch
    from torch.utils.data import DataLoader
    from afm_exp.dataset import FixedDataset
    from afm_generalization.model import GeometryQwen
    from afm_qwen.common import atomic_json, seed_all
    from scripts.make_generalization_configs import make_config
    from train_generalization import backward_batch

    torch.set_num_threads(4)
    device = torch.device("cuda:0")
    full = next(iter(DataLoader(FixedDataset(args.data, "train"), batch_size=8)))
    full = {k: v.to(device) if torch.is_tensor(v) else v for k, v in full.items()}
    result = dict(effective_batch=8, measured_updates=2, warmup_updates=1, cases=[],
                  limitation="Shared GPU, fixed in-memory TRAIN inputs; excludes online synthesis and validation")
    for auxiliary in (False, True):
        for micro in (1, 4, 8):
            seed_all(20261104)
            cfg = make_config("robust", "formal", 20261104)
            cfg["training"].update(micro_batch=micro, accumulation=8//micro)
            model = GeometryQwen(cfg["model"], device)
            optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
            timings = []
            torch.cuda.reset_peak_memory_stats(device)
            for iteration in range(3):
                torch.cuda.synchronize(device)
                start = time.perf_counter()
                optimizer.zero_grad(set_to_none=True)
                for begin in range(0, 8, micro):
                    batch = {k: v[begin:begin+micro] for k, v in full.items()}
                    backward_batch(model, batch, cfg, device, divisor=8//micro, regularize=auxiliary)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                optimizer.step()
                torch.cuda.synchronize(device)
                if iteration:
                    timings.append(time.perf_counter()-start)
            case = dict(auxiliary=auxiliary, micro_batch=micro, accumulation=8//micro,
                        mean_update_s=sum(timings)/len(timings), timings_s=timings,
                        peak_allocated_gib=torch.cuda.max_memory_allocated(device)/2**30)
            result["cases"].append(case)
            atomic_json(result, args.output)
            print(json.dumps(case), flush=True)
            del model, optimizer
            torch.cuda.empty_cache()
    atomic_json(result, args.output)


if __name__ == "__main__":
    main()
