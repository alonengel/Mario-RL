"""The trainers' reward flags, shared so DDQN and PPO parse and record them the same way.

    p = argparse.ArgumentParser(...)
    add_reward_args(p)
    args = p.parse_args(argv)
    variant, config = resolve_reward_args(args, p)       # config is None for --reward default

Flags:
    --reward {default,shaped}     default = the gym-super-mario-bros 9.1.0 reward (stage 1/2,
                                  unchanged); shaped = shaping.rewards.ShapedReward's reward
    --shaping-config PATH         JSON or YAML file with a (partial) ShapingConfig mapping
    --shaping KEY=VALUE           override one ShapingConfig field (repeatable), applied after
                                  the file, e.g. --shaping death_penalty=-50 --shaping stall_frames=120

--shaping / --shaping-config with --reward default are an error: the default reward has no
coefficients, so a silently ignored config would mislabel the run.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import fields
from pathlib import Path

from .rewards import VARIANTS, ShapingConfig


def add_reward_args(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group("reward (stage 3)")
    g.add_argument("--reward", choices=list(VARIANTS), default="default",
                   help="default = gym-super-mario-bros 9.1.0 reward (stage 1/2 behaviour, default); "
                        "shaped = shaping.rewards.ShapedReward (stage-3 README)")
    g.add_argument("--shaping-config", default=None, metavar="PATH",
                   help="JSON or YAML file with ShapingConfig fields (only with --reward shaped)")
    g.add_argument("--shaping", action="append", default=[], metavar="KEY=VALUE",
                   help="override one ShapingConfig field, repeatable (only with --reward shaped); "
                        f"fields: {', '.join(f.name for f in fields(ShapingConfig))}")


def parse_overrides(items: list[str]) -> dict:
    """["death_penalty=-50", "stall_frames=120"] -> {"death_penalty": -50.0, "stall_frames": 120}.

    Each value is converted to the type of the field's default (int or float).
    """
    defaults = ShapingConfig()
    known = {f.name for f in fields(ShapingConfig)}
    out: dict = {}
    for item in items:
        if "=" not in item:
            raise ValueError(f"--shaping expects KEY=VALUE, got {item!r}")
        key, value = (s.strip() for s in item.split("=", 1))
        if key not in known:
            raise ValueError(f"unknown ShapingConfig field {key!r}; known: {sorted(known)}")
        kind = type(getattr(defaults, key))
        try:
            number = float(value)
        except ValueError as exc:
            raise ValueError(f"--shaping {key}: cannot read {value!r} as a number") from exc
        if kind is int:
            if not number.is_integer():
                raise ValueError(f"--shaping {key} must be an integer, got {value!r}")
            number = int(number)
        out[key] = number
    return out


def load_config_file(path: str | Path) -> dict:
    """Read a JSON (.json) or YAML (.yaml/.yml, needs PyYAML) mapping of ShapingConfig fields."""
    path = Path(path)
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() in (".yaml", ".yml"):
        import yaml  # PyYAML, in requirements-common.txt

        data = yaml.safe_load(text)
    else:
        data = json.loads(text)
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected a mapping of ShapingConfig fields, got {type(data).__name__}")
    return data


def build_config(config_file: str | None = None, overrides: list[str] | None = None) -> ShapingConfig:
    """ShapingConfig defaults <- the file <- the KEY=VALUE overrides (later wins)."""
    raw = load_config_file(config_file) if config_file else {}
    d = parse_overrides([f"{k}={v}" for k, v in raw.items()])  # same key/type checks as --shaping
    d.update(parse_overrides(overrides or []))
    return ShapingConfig.from_dict(d)


def resolve_reward_args(args: argparse.Namespace, parser: argparse.ArgumentParser | None = None):
    """(variant, ShapingConfig or None) from the parsed flags; parser.error() on a bad combination."""
    def fail(msg: str):
        if parser is not None:
            parser.error(msg)
        raise ValueError(msg)

    if args.reward == "default":
        if args.shaping or args.shaping_config:
            fail("--shaping / --shaping-config only apply to --reward shaped")
        return "default", None
    try:
        return "shaped", build_config(args.shaping_config, args.shaping)
    except (OSError, ValueError, TypeError) as exc:
        fail(f"bad shaping config: {exc}")


def reward_summary(variant: str, config: ShapingConfig | None, config_file: str | None = None) -> dict:
    """The summary.json["config"]["reward"] block (same keys for both trainers)."""
    return {
        "variant": variant,
        "description": ("gym-super-mario-bros 9.1.0 default (clipped to +-15 per frame)" if variant == "default"
                        else "shaping.rewards.ShapedReward (stage-3 README: progress, completion, death, "
                             "stall, time; per frame, unclipped)"),
        "shaping_config": config.to_dict() if config is not None else None,
        "shaping_config_file": str(Path(config_file).resolve()) if config_file else None,
        "wrapper": "shaping.rewards.make_shaped_env: ShapedReward after JoypadSpace, before SkipFrame",
        "logged_returns": "metrics.csv/eval.csv: return = the variant's (training) reward; "
                          "default_return = the 9.1.0 default reward for every episode; "
                          "shaped_return only for the shaped variant",
    }
