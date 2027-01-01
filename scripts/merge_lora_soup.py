#!/usr/bin/env python3
"""Exact linear weight-space merge (Model Soup) of multiple LoRA adapters into base model:
    W_soup = W_base + sum_i w_i * (alpha_i / r_i) * (B_i @ A_i)
Avoids cross-term artifacts from naive A/B averaging.
"""
import argparse, json, os
import torch
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM, AutoTokenizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_model", default="Qwen/Qwen3-4B")
    ap.add_argument("--adapters", nargs="+", required=True)
    ap.add_argument("--weights", nargs="+", type=float, default=None)
    ap.add_argument("--output_dir", required=True)
    args = ap.parse_args()

    n = len(args.adapters)
    weights = args.weights if args.weights is not None else [1.0 / n] * n
    assert len(weights) == n, "weights length must match adapters"
    print(f"Merging {n} LoRA adapters into {args.base_model} with weights={weights}", flush=True)

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(args.base_model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.base_model, dtype=torch.bfloat16, local_files_only=True
    ).to(device)
    param_dict = dict(model.named_parameters())

    # Accumulate fp32 deltas per weight key for exactness
    deltas = {}
    for adir, w in zip(args.adapters, weights):
        cfg = json.load(open(os.path.join(adir, "adapter_config.json")))
        scaling = float(cfg["lora_alpha"]) / float(cfg["r"])
        sf_path = os.path.join(adir, "adapter_model.safetensors")
        sd = load_file(sf_path, device=device)
        a_keys = [k for k in sd if ".lora_A." in k]
        print(f"  + {w:.4f} * {os.path.basename(os.path.dirname(adir))}/{os.path.basename(adir)} (r={cfg['r']}, alpha={cfg['lora_alpha']}, {len(a_keys)} modules)", flush=True)
        for ak in a_keys:
            bk = ak.replace(".lora_A.", ".lora_B.")
            # Strip PEFT prefix "base_model.model." and suffix ".lora_A.weight"
            base_key = ak.replace("base_model.model.", "").replace(".lora_A.weight", ".weight")
            assert base_key in param_dict, f"Missing base param: {base_key}"
            A = sd[ak].float()
            B = sd[bk].float()
            dW = (w * scaling) * (B @ A)
            if base_key in deltas:
                deltas[base_key].add_(dW)
            else:
                deltas[base_key] = dW
        del sd

    with torch.no_grad():
        for k, dW in deltas.items():
            p = param_dict[k]
            p.copy_((p.float() + dW).to(p.dtype))

    os.makedirs(args.output_dir, exist_ok=True)
    model.cpu().save_pretrained(args.output_dir, safe_serialization=True)
    tok.save_pretrained(args.output_dir)
    print(f"Saved merged soup model to {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
