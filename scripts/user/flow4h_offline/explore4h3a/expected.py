"""Pre-registered synthetic_offline checks. The evaluator alone imports these answers."""
# Fixed left priority; swapping tie order swaps the first side and E3/E4 counts.
ORDER = {
    "E3": ("L", "L", "L"),
    "E4": ("LR", "LR", "LR"),
    "E5": ("LR", "LR", "LR"),
    "E6": ("LR", "LR", "R"),
    "opposite": ("L", "L", "RL"),
    "stale": ("LR", "LR", "LR"),
}
J = (1.40, -.10)
PARALLEL_M = (.01, -.01)
REVERSE = {"expiry": (181, 183), "cancel": (), "close": (181,), "missing_ack": ()}
# Center request, revoke, handoff, close; external exit, stop, closure; propose, approve,
# actual start, shift completion, new segment local 0, first distinguishing sample.
CENTER = (100, 101, 180, 184)
CONFIRM = (185, 186, 187)
SIDE = (187, 188, 189, 191, 192, 271)
