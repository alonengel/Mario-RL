"""Which buttons the agent has. Chosen before the game is imported, and inherited by worker processes.

`--actions simple7` on train_ppo.py or eval_generalization.py: the library's SIMPLE_MOVEMENT, which includes
pressing nothing; `complex12` adds left jumps, down and up. Default `right2`: the tutorial's two buttons, unchanged.
"""
import os

ENV = "MARIO_ACTIONS"
SETS = {
    "right2": [["right"], ["right", "A"]],
    "simple7": [["NOOP"], ["right"], ["right", "A"], ["right", "B"], ["right", "A", "B"], ["A"], ["left"]],
    # the library's COMPLEX_MOVEMENT: also jump left, down and up
    "complex12": [["NOOP"], ["right"], ["right", "A"], ["right", "B"], ["right", "A", "B"], ["A"], ["left"], ["left", "A"], ["left", "B"],
                  ["left", "A", "B"], ["down"], ["up"]],
}


def current() -> list:
    return SETS[os.environ.get(ENV, "right2")]


def take_flag(argv: list) -> None:
    """Remove `--actions NAME` from argv and select that set."""
    if "--actions" in argv:
        i = argv.index("--actions")
        if i + 1 >= len(argv) or argv[i + 1] not in SETS:
            raise SystemExit(f"--actions needs one of {sorted(SETS)}")
        os.environ[ENV] = argv[i + 1]
        del argv[i:i + 2]
    else:
        os.environ.pop(ENV, None)
