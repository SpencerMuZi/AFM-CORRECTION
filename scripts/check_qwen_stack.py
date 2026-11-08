"""Real HF/PEFT API test with a tiny RANDOM model; no download or optimizer step."""
from pathlib import Path
import re
import sys
import tempfile

import torch
from peft import LoraConfig, get_peft_model, set_peft_model_state_dict
from peft.utils.save_and_load import load_peft_weights
from transformers import Qwen3VLConfig, Qwen3VLForConditionalGeneration

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from afm_qwen.common import ROOT, atomic_json, environment


def main():
    torch.set_num_threads(4)
    torch.manual_seed(7)
    config = Qwen3VLConfig(
        text_config=dict(vocab_size=128, hidden_size=64, intermediate_size=128,
                         num_hidden_layers=3, num_attention_heads=4, num_key_value_heads=2,
                         head_dim=16, rope_scaling={"rope_type": "default", "mrope_section": [2, 3, 3],
                                                   "mrope_interleaved": True}, use_cache=False),
        vision_config=dict(depth=2, hidden_size=32, intermediate_size=64, num_heads=4,
                           patch_size=16, spatial_merge_size=2, temporal_patch_size=2,
                           out_hidden_size=64, num_position_embeddings=16, deepstack_visual_indexes=[0, 1]),
        image_token_id=90, video_token_id=93, vision_start_token_id=91, vision_end_token_id=92)
    base = Qwen3VLForConditionalGeneration(config)
    base.lm_head = torch.nn.Identity()
    base.requires_grad_(False)
    pattern = r"model\.language_model\.layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|o_proj)"
    targets = [n for n, _ in base.named_modules() if re.fullmatch(pattern, n)]
    assert len(targets) == 12
    model = get_peft_model(base, LoraConfig(r=2, lora_alpha=4, target_modules=targets, lora_dropout=0.))
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    inputs = dict(input_ids=torch.tensor([[91] + [90] * 72 + [92, 3]]),
                  attention_mask=torch.ones(1, 75, dtype=torch.long),
                  pixel_values=torch.randn(288, 3 * 2 * 16 * 16), image_grid_thw=torch.tensor([[1, 12, 24]]),
                  use_cache=False, return_dict=True)
    out = model.get_base_model().model(**inputs).last_hidden_state
    (out.square().mean() + out[:, :, 0].mean()).backward()
    grads = [p.grad for n, p in model.named_parameters() if "lora_B" in n]
    assert grads and all(g is not None and torch.isfinite(g).all() for g in grads)
    assert any(g.abs().max() > 0 for g in grads)
    assert all(p.grad is None for n, p in model.named_parameters() if "lora_" not in n)
    model.eval()
    with torch.no_grad():
        before = model.get_base_model().model(**inputs).last_hidden_state
    with tempfile.TemporaryDirectory() as folder:
        model.save_pretrained(folder, save_embedding_layers=False)
        with torch.no_grad():
            for p in model.parameters():
                if p.requires_grad:
                    p.add_(.01)
        set_peft_model_state_dict(model, load_peft_weights(folder, device="cpu"))
        with torch.no_grad():
            after = model.get_base_model().model(**inputs).last_hidden_state
    torch.testing.assert_close(before, after)
    report = dict(passed=True, model="tiny RANDOM Qwen3-VL; not pretrained 4B", optimizer_updates=0,
                  checks=["multimodal hidden state", "LoRA target names", "non-reentrant checkpointing + backward",
                          "frozen base", "perturbed adapter save/reload"],
                  environment=environment(torch.device("cpu")))
    atomic_json(report, ROOT / "reports/qwen/environment/tiny_stack_check.json")
    print(report)


if __name__ == "__main__":
    main()
