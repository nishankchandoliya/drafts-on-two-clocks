# shared helpers for the numerics audit: model loading, prompts and bit compares
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch

from bench.env_check import TARGET, TARGET_REVISION, load_inputs

DTYPES = {"float16": torch.float16, "float32": torch.float32}
INT_OF = {2: torch.int16, 4: torch.int32, 8: torch.int64}  #same size int type, to compare raw bits


def add_args(ap):
    ap.add_argument("--model", default=TARGET)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", default="float16")
    ap.add_argument("--quick", action="store_true", help="only a few prompts (cpu dry runs)")


def load_model(args):
    from transformers import AutoModelForCausalLM
    rev = TARGET_REVISION if args.model == TARGET else None
    model = AutoModelForCausalLM.from_pretrained(args.model, revision=rev, dtype=DTYPES[args.dtype])
    return model.to(args.device).eval()


def prompts(vocab, quick=False):
    """Public requests (without exact repeats) plus seeded synthetic ones"""
    data = load_inputs()
    seen, reqs = set(), []
    for r in data["burst"] + data["pressure"]:
        key = (tuple(r["prompt_ids"]), r["output_tokens"])
        if key in seen:  # b8 = b0 and b10 = b2 add nothing to a bit test
            continue
        seen.add(key)
        reqs.append({k: r[k] for k in ("request_id", "prompt_ids", "output_tokens")})
    if quick:
        reqs = reqs[:3]

    rng = random.Random(1234)
    top = min(vocab, 151643)  # ordinary token ids only
    rand = lambda n: [rng.randrange(top) for _ in range(n)]
    # chunk edges, a 1 token prompt with 64 outputs, the longest prompt and the two warmup prompts
    synth = [("x_len1", rand(1), 64), ("x_len127", rand(127), 8), ("x_len129", rand(129), 8),
             ("x_len300", rand(300), 16), ("x_len768", rand(768), 4),
             ("x_rep17", [17] * 32, 3), ("x_rep21", [21] * 160, 3)]
    return reqs + [{"request_id": k, "prompt_ids": p, "output_tokens": n} for k, p, n in synth]



def compare(a, b):
    """Bit compare of two tensors: number of elements whose bits differ and the largest abs difference"""
    a, b = a.detach().contiguous(), b.detach().contiguous()
    if a.shape != b.shape or a.dtype != b.dtype:
        return {"equal": False, "n_diff": -1, "max_abs": None,
                "note": f"{tuple(a.shape)} {a.dtype} vs {tuple(b.shape)} {b.dtype}"}
    it = INT_OF[a.element_size()]
    ne = a.view(it) != b.view(it)
    n = int(ne.sum())
    mx = float((a[ne].float() - b[ne].float()).abs().max()) if n else 0.0
    return {"equal": n == 0, "n_diff": n, "max_abs": mx}


def tally():
    return {"compared": 0, "unequal": 0, "n_diff": 0, "max_abs": 0.0, "first_unequal": None}


def add(t, c, where=""):
    t["compared"] += 1
    if not c["equal"]:
        t["unequal"] += 1
        t["n_diff"] += max(c["n_diff"], 0)
        t["max_abs"] = max(t["max_abs"], c["max_abs"] or 0.0)
        if t["first_unequal"] is None:
            t["first_unequal"] = where
    return c["equal"]


def env_record(model, args):
    import transformers
    from bench.env_check import where
    cuda = torch.cuda.is_available() and str(args.device).startswith("cuda")
    return {"place": where(), "gpu": torch.cuda.get_device_name(0) if cuda else "cpu",
            "torch": torch.__version__, "cuda": torch.version.cuda, "transformers": transformers.__version__,
            "model": args.model, "revision": TARGET_REVISION if args.model == TARGET else None,
            "dtype": args.dtype, "attn_implementation": model.config._attn_implementation,
            "fp16_reduced_precision_reduction": torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction}


def record_inputs(model, fn):
    """Run fn() with pre-hooks on every Linear and RMSNorm module and return {module name: input}.
    If a module runs more than once only the last input is kept"""
    got, hs = {}, []
    for name, mod in model.named_modules():
        if isinstance(mod, torch.nn.Linear) or type(mod).__name__.endswith("RMSNorm"):
            hs.append(mod.register_forward_pre_hook(lambda m, a, n=name: got.__setitem__(n, a[0].detach().clone())))
    try:
        fn()
    finally:
        for h in hs:
            h.remove()
    return got


def op_names(model):
    # the row-wise ops of a decode, in model order: 9 per layer, then the final norm and lm_head
    return [n for n, m in model.named_modules()
            if isinstance(m, torch.nn.Linear) or type(m).__name__.endswith("RMSNorm")]


def ulp_gap(a, b):
    """Number of fp16 steps from b up to a (a >= b), for scalar fp16 tensors"""
    def key(x):
        i = int(x.detach().to(torch.float16).view(torch.int16))
        return i if i >= 0 else -(i & 0x7FFF)  #negative numbers count down from zero
    return key(a) - key(b)
