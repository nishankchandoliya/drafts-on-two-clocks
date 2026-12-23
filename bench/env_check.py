"""Record the GPU runtime and check that the pinned target loads.

Run it after benchmark/setup_t4.py. It writes one json file to results/env/
and also tokenizes the public traces to public-inputs.json and checks them
"""
import argparse
import importlib.util
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

TARGET = "Qwen/Qwen2.5-1.5B"
TARGET_REVISION = "8faed761d45a263340a0528343f099c05c9a4323"


def where():
    if os.environ.get("KAGGLE_KERNEL_RUN_TYPE"):
        return "kaggle"
    if os.environ.get("COLAB_RELEASE_TAG") or os.path.isdir("/content"):
        return "colab"
    return "local"


def load_prepare():
    # load the kit script by its path. kaggle ships another package called "benchmark"
    # and python picks that one over our folder, so a normal import fails there
    spec = importlib.util.spec_from_file_location("prepare_inputs", ROOT / "benchmark" / "prepare_inputs.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.prepare


def load_inputs(path=None):
    # tokenized public traces. if the file is not there yet it is made with the kit converter
    f = Path(path) if path else ROOT / "public-inputs.json"
    if not f.is_file():
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(TARGET, revision=TARGET_REVISION)
        manifest = json.loads((ROOT / "public-workloads.json").read_text(encoding="utf-8"))
        f.write_text(json.dumps(load_prepare()(manifest, tok), indent=2) + "\n", encoding="utf-8")
    return json.loads(f.read_text(encoding="utf-8"))


def sh(cmd):
    #small helper so a missing tool never stops the check
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        return (r.stdout + r.stderr).strip()
    except Exception as e:
        return f"failed: {e}"



def check_inputs(inputs, manifest):
    """Compare the tokenized traces with the lengths asked in public-workloads.json"""
    problems = []
    for name in ("burst", "pressure"):
        rows, reqs = manifest[name], inputs[name]
        if len(rows) != len(reqs):
            problems.append(f"{name}: {len(reqs)} requests, expected {len(rows)}")
            continue
        for row, req in zip(rows, reqs):
            rid = row["request_id"]
            if req["request_id"] != rid:
                problems.append(f"{name}: order changed at {rid}")
            if len(req["prompt_ids"]) != row["prompt_tokens"]:
                problems.append(f"{rid}: prompt has {len(req['prompt_ids'])} ids, expected {row['prompt_tokens']}")
            if req["output_tokens"] != row["output_tokens"]:
                problems.append(f"{rid}: output_tokens mismatch")
            if req["steady"] != row.get("steady", False):
                problems.append(f"{rid}: steady flag mismatch")
            if req["arrival_ms"] != row["arrival_ms"]:
                problems.append(f"{rid}: arrival mismatch")
    return problems


def gpu_info():
    q = "name,driver_version,clocks.sm,clocks.max.sm,clocks.mem,temperature.gpu,power.draw,power.limit"
    return {
        "nvidia_smi": sh(["nvidia-smi"]),
        "gpu_query": sh(["nvidia-smi", f"--query-gpu={q}", "--format=csv"]),
        "lscpu": sh(["lscpu"]),
        "mem": sh(["free", "-m"]),
    }


def lib_info(torch, transformers):
    cuda = torch.cuda
    info = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "transformers": transformers.__version__,
        "device_count": cuda.device_count(),
        "gpu": cuda.get_device_name(0) if cuda.is_available() else None,
        "capability": list(cuda.get_device_capability(0)) if cuda.is_available() else None,
        "kernels_pkg_installed": importlib.util.find_spec("kernels") is not None,  # hub kernels could swap rmsnorm / rotary
        "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "CUBLAS_WORKSPACE_CONFIG": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        "USE_HUB_KERNELS": os.environ.get("USE_HUB_KERNELS"),
    }
    b = torch.backends
    info["sdpa_enabled"] = {
        "flash": b.cuda.flash_sdp_enabled(),
        "mem_efficient": b.cuda.mem_efficient_sdp_enabled(),
        "math": b.cuda.math_sdp_enabled(),
        "cudnn": b.cuda.cudnn_sdp_enabled(),
    }
    info["matmul_flags"] = {
        "fp16_reduced_precision_reduction": b.cuda.matmul.allow_fp16_reduced_precision_reduction,
        "allow_tf32": b.cuda.matmul.allow_tf32,
        "cudnn_allow_tf32": b.cudnn.allow_tf32,
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
    }
    return info


def model_info(model, torch):
    c = model.config
    rope = getattr(c, "rope_parameters", None) or {}
    info = {
        "num_hidden_layers": c.num_hidden_layers,
        "hidden_size": c.hidden_size,
        "intermediate_size": c.intermediate_size,
        "num_attention_heads": c.num_attention_heads,
        "num_key_value_heads": c.num_key_value_heads,
        "head_dim": getattr(c, "head_dim", None) or c.hidden_size // c.num_attention_heads,
        "vocab_size": c.vocab_size,
        "tie_word_embeddings": c.tie_word_embeddings,
        "eos_token_id": c.eos_token_id,
        "bos_token_id": c.bos_token_id,
        "rms_norm_eps": c.rms_norm_eps,
        "rope_theta": rope.get("rope_theta"),
        "rope_type": rope.get("rope_type"),
        "max_position_embeddings": c.max_position_embeddings,
        "use_sliding_window": getattr(c, "use_sliding_window", None),
        "layer_types": sorted(set(getattr(c, "layer_types", []) or [])),
        "hidden_act": c.hidden_act,
        "attn_implementation": c._attn_implementation,
        "dtype": str(next(model.parameters()).dtype),
        "lm_head_tied": model.lm_head.weight.data_ptr() == model.model.embed_tokens.weight.data_ptr(),
    }
    n = sum(p.numel() for p in model.parameters())
    info["params"] = n
    info["weights_mib"] = round(n * 2 / 2**20, 1)
    return info



def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    ap.add_argument("--skip-model", action="store_true")
    args = ap.parse_args()

    place = where()
    out = Path(args.out) if args.out else ROOT / "results" / "env" / f"{place}_t4.json"
    out.parent.mkdir(parents=True, exist_ok=True)

    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer
    prepare = load_prepare()

    rec = {"where": place, "time_utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime())}
    rec.update(gpu_info())
    rec.update(lib_info(torch, transformers))
    rec["target"] = TARGET
    rec["target_revision"] = TARGET_REVISION

    # tokenize the public traces with the pinned tokenizer, same as the kit does
    tok = AutoTokenizer.from_pretrained(TARGET, revision=TARGET_REVISION)
    manifest = json.loads((ROOT / "public-workloads.json").read_text(encoding="utf-8"))
    inputs = prepare(manifest, tok)
    (ROOT / "public-inputs.json").write_text(json.dumps(inputs, indent=2) + "\n", encoding="utf-8")
    rec["input_problems"] = check_inputs(inputs, manifest)
    rec["tokenizer_eos_id"] = tok.eos_token_id
    print("inputs ok" if not rec["input_problems"] else rec["input_problems"])

    if not args.skip_model:
        t0 = time.perf_counter()
        model = AutoModelForCausalLM.from_pretrained(TARGET, revision=TARGET_REVISION, dtype=torch.float16)
        model = model.to("cuda").eval()
        torch.cuda.synchronize()
        rec["load_s"] = round(time.perf_counter() - t0, 1)
        rec["model"] = model_info(model, torch)

        # one 128 token forward on the first burst prompt: only a smoke test, the oracle is written seperately
        ids = torch.tensor([inputs["burst"][0]["prompt_ids"]], device="cuda")
        with torch.no_grad():
            for _ in range(3):  # warm up
                logits = model(ids).logits
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            logits = model(ids).logits
            torch.cuda.synchronize()
        rec["smoke"] = {
            "prompt": "b0 (128 tokens)",
            "forward_ms": round((time.perf_counter() - t0) * 1000, 2),
            "logits_shape": list(logits.shape),
            "first_token": int(torch.argmax(logits[0, -1])),
            "peak_mib": round(torch.cuda.max_memory_allocated() / 2**20, 1),
        }
        rec["gpu_query_after"] = sh(["nvidia-smi", "--query-gpu=clocks.sm,temperature.gpu,power.draw", "--format=csv"])

    out.write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
    print("wrote", out)
    print(json.dumps({k: rec[k] for k in ("gpu", "torch", "transformers", "kernels_pkg_installed", "sdpa_enabled")}, indent=2))
    if "model" in rec:
        print(json.dumps(rec["model"], indent=2))
        print(json.dumps(rec["smoke"], indent=2))


if __name__ == "__main__":
    main()
