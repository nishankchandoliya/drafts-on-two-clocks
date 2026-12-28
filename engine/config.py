"""Every switch of the engine in one place

V1 is the submitted setting of v1.0. A setting is V1 with some switches changed, submission.build() makes
the engine from it. With every later switch at its V1 value the engine is exactly v1.0

CLASS says what a switch does to the bits, with the audit test behind it:
E: every forward keeps the oracle's shape, only the order or the number of forwards changes
G: another shape, the bits differ from the oracle and a token can flip. these stay off
"""
V1 = {
    "scheduler": True,      # two-clock scheduler, off = the reference engine's order
    "prefix": True,         # exact prefix cache
    "graphs": True,         # cuda graphs for the decode, off = the same lean decode run eagerly
    "chunk_graphs": False,  # full prefill chunks as cuda graphs too, off = the model's own forward
    "gap_ms": 210,          # the scheduler's G, see submission.py
    "per_stream_ms": 0,     # added to G for every running stream
    "guess": "max",         # cost guess of the scheduler: the slowest ("max") or the "median" of the last 8 forwards
    "batched": False,       # one decode forward for all streams. "auto": only if the self test finds equal bits, "force": always
    "mixed": 0,             # prompt tokens of a chunk that carries the decode rows of all streams along, 0 = off
}
CLASS = {
    "scheduler": ("E", "T1"), "prefix": ("E", "T1, T2"), "graphs": ("E", "T4"), "gap_ms": ("E", "T1"),
    "chunk_graphs": ("E", "T4 and audit/lean_bitwise.py --chunks"),
    "per_stream_ms": ("E", "T1"), "guess": ("E", "T1"), "batched": ("G", "T6"), "mixed": ("G", "T7"),
}

# names for our own checks (bench/run_practice.py --variants ...), the judge only calls the first two
NAMED = {
    "optimized": {},
    "ablation": {"scheduler": False, "prefix": False},
    "no-prefix": {"prefix": False},
    "no-sched": {"scheduler": False},
    "no-graphs": {"graphs": False},
    "batched": {"batched": "force"},
    "mixed": {"batched": "force", "mixed": 128},
}
LETTER = {"g": "gap_ms", "n": "per_stream_ms", "c": "mixed"}


def setting(name):
    """The switches of a name. "+" changes single values: optimized+g170 sets G to 170 ms,
    optimized+g75+n20 also adds 20 ms per stream, optimized+med takes the median cost guess,
    optimized+chunks runs full prefill chunks as graphs and mixed+c256 lets a mixed chunk have
    256 prompt tokens"""
    base, *mods = name.split("+")
    if base not in NAMED:
        raise ValueError(f"unknown setting: {name}")
    s = {**V1, **NAMED[base]}
    for m in mods:
        if m == "med":
            s["guess"] = "median"
        elif m == "chunks":
            s["chunk_graphs"] = True
        elif m[:1] in LETTER and m[1:].isdigit():
            s[LETTER[m[0]]] = int(m[1:])
        else:
            raise ValueError(f"unknown change {m!r} in {name}")
    return s
