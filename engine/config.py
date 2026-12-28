"""Every switch of the engine in one place

V1 is the setting of v1.0. A setting is V1 with some switches changed, submission.build() makes the engine
from it. With every later switch at its V1 value the engine is exactly v1.0. SUBMITTED is what the
optimized variant changes and ABLATION is the same engine without any graphs

CLASS says what a switch does to the bits, with the audit test behind it:
E: every forward keeps the oracle's shape, only the order or the number of forwards changes
G: another shape, the bits differ from the oracle and a token can flip. these stay off
"""
import re

V1 = {
    "scheduler": True,      # two-clock scheduler, off = the reference engine's order
    "prefix": True,         # exact prefix cache
    "graphs": True,         # cuda graphs for the decode, off = the same lean decode run eagerly
    "chunk_graphs": False,  # prefill chunks as cuda graphs too: "full" ones of 128 tokens or "all" of them
    "gap_ms": 210,          # the scheduler's G, picked by sim/sweep.py on the colab costs
    "per_stream_ms": 0,     # added to G for every running stream
    "guess": "max",         # cost guess of the scheduler: the slowest ("max") or the "median" of the last 8 forwards
    "batched": False,       # one decode forward for all streams. "auto": only if the self test finds equal bits, "force": always
    "mixed": 0,             # prompt tokens of a chunk that carries the decode rows of all streams along, 0 = off
    "lookup": 0,            # most draft tokens per forward from the request's own text, 0 = off
    "draft": 0,             # the same from Qwen2.5-0.5B
    "guard": 0,             # class G tokens need a margin of more than this many fp16 steps, 0 = no guard
    "twins": False,         # equal prompts share their output tokens
    "pipeline": False,      # launch the next forward while the last one still runs
}
CLASS = {
    "scheduler": ("E", "T1"), "prefix": ("E", "T1, T2"), "graphs": ("E", "T4"), "gap_ms": ("E", "T1"),
    "chunk_graphs": ("E", "T4, T11 and audit/lean_bitwise.py --chunks"),
    "per_stream_ms": ("E", "T1"), "guess": ("E", "T1"), "batched": ("G", "T6"), "mixed": ("G", "T7"),
    "lookup": ("G", "T9"), "draft": ("G", "T9"), "guard": ("E", "T10"), "twins": ("E", "T1"), "pipeline": ("E", "T4"),
}
SUBMITTED = {"scheduler": False, "chunk_graphs": "all"}
ABLATION = {"scheduler": False, "graphs": False}


#names for our own checks (bench/run_practice.py --variants ...), the judge only calls the first two. The others start from v1
NAMED = {
    "optimized": SUBMITTED,
    "ablation": ABLATION,
    "v1": {},
    "v1-ablation": {"scheduler": False, "prefix": False},
    "no-prefix": {"prefix": False},
    "no-sched": {"scheduler": False},
    "no-graphs": {"graphs": False},
    "batched": {"batched": "force"},
    "mixed": {"batched": "force", "mixed": 128},
}
# what can follow a name with a "+". the first kind takes a number, for some it can be left out
NUMBER = {"g": ("gap_ms", None), "n": ("per_stream_ms", None), "c": ("mixed", None),
          "lookup": ("lookup", 7), "draft": ("draft", 4), "guard": ("guard", 6)}
FLAG = {"med": ("guess", "median"), "chunks": ("chunk_graphs", "full"), "allchunks": ("chunk_graphs", "all"),
        "sched": ("scheduler", True), "noprefix": ("prefix", False), "twins": ("twins", True), "pipe": ("pipeline", True)}


def setting(name):
    """The switches of a name. "+" changes single values: v1+g170 sets G to 170 ms, v1+g75+n20 also adds 20 ms
    per stream, v1+med takes the median cost guess, no-sched+chunks runs full prefill chunks as graphs,
    mixed+c256 lets a mixed chunk have 256 prompt tokens and optimized+lookup+guard checks draft tokens
    from the prompt under the margin guard"""
    base, *mods = name.split("+")
    if base not in NAMED:
        raise ValueError(f"unknown setting: {name}")
    s = {**V1, **NAMED[base]}
    for m in mods:
        word, number = re.fullmatch(r"([a-z]*)(\d*)", m).groups() if re.fullmatch(r"[a-z]*\d*", m) else (m, "")
        if word in FLAG and not number:
            key, val = FLAG[word]
        elif word in NUMBER and (number or NUMBER[word][1]):
            key, val = NUMBER[word][0], int(number or NUMBER[word][1])
        else:
            raise ValueError(f"unknown change {m!r} in {name}")
        s[key] = val
    return s

def same_bits(s):
    #false when a class G switch is on, then a token can differ from the oracle's
    return all(s[k] == V1[k] for k, (c, _) in CLASS.items() if c == "G")
