"""Reproducibility check for a Mario-RL checkout (stage 5, checklist in public/stages/stage-5-report/).

    python public/project/scripts/repro_check.py                       (checks the repo this file is in)
    python public/project/scripts/repro_check.py --repo <clone> --out <scratch dir>
    python public/project/scripts/repro_check.py --repo <clone> --quick   (file + self-check rows only)

Run it with the project venv's python (torch 2.14, gymnasium, gym-super-mario-bros 9.1.0, SB3);
the same interpreter runs every child check (override with --python). Nothing is installed or
downloaded. The checked repo is only read: every check writes under --out (default: a new temp
folder, kept so the logs can be read; --clean removes it). Each child gets
PYTHONPATH=<repo>/public/project/src and no MARIO_OUT / MARIO_COMMIT, so nothing leaks in from the
calling shell.

Checks (one row each in the PASS/FAIL table):
  git              commit + dirty state of the checked repo (INFO)
  files:core       files the committed stages 0-2 need (FAIL if one is missing)
  files:later      stage 3-5 files (MISS, not FAIL: they appear as the stages land)
  hygiene          no API-key-like strings (FAIL) and no absolute user paths (WARN) in public/project/
  smoke_test       public/project/scripts/smoke_test.py: env steps and a finite DQN loss (--skip-smoke)
  selftest:*       baseline_ddqn.selftest, mario_common.selfcheck, shaping.selfcheck,
                   ppo_sb3.selftest, generalization.selfcheck (SKIP if the package is absent)
  baselines        eval_baselines.py --policy all --episodes 2 --seed 0 into --out
  floor-replay     those 2 episodes equal the committed stage-1 record (experiments/stage-1-baseline/
                   2026-11-19_baselines-1-1/s0): the emulator is deterministic, so to the digit
  ddqn-tiny        train_baseline_ddqn.py, RUN.md section 2 command (2 episodes, burn-in 100)
  ddqn-replay      the stage-1 CPU smoke command replays its committed record
                   (2026-11-19_smoke-run/stage1-smoke-cpu): return/length/max_x exact, loss/Q 1e-4 rel.
  ddqn-stop        a pre-existing <out>/STOP ends the run cleanly (status "stopped", exit 0)
  ppo-tiny         train_ppo.py, 1,024 steps, 2 SubprocVecEnv workers, 2 eval points
  analyze_runs     analyze_runs.py over the two tiny runs writes comparison.csv (SKIP if absent)
  make_figures     make_figures.py --help exits 0 (SKIP if absent)

Exit code: 0 if no row is FAIL, else 1. Writes <out>/repro_report.json and <out>/repro_report.md
plus one log per check in <out>/logs/.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

SRC = "public/project/src"
SCRIPTS = "public/project/scripts"

CORE_FILES = [
    "README.md",
    "public/README.md",
    "public/project/README.md",
    "public/project/requirements-common.txt",
    "public/project/requirements-cu126.txt",
    "public/project/requirements-rocm.txt",
    f"{SCRIPTS}/smoke_test.py",
    f"{SCRIPTS}/train_baseline_ddqn.py",
    f"{SCRIPTS}/train_ppo.py",
    f"{SCRIPTS}/eval_baselines.py",
    f"{SRC}/baseline_ddqn/env.py",
    f"{SRC}/baseline_ddqn/agent.py",
    f"{SRC}/baseline_ddqn/net.py",
    f"{SRC}/baseline_ddqn/train.py",
    f"{SRC}/baseline_ddqn/selftest.py",
    f"{SRC}/baseline_ddqn/evaluate_baselines.py",
    f"{SRC}/mario_common/run_io.py",
    f"{SRC}/mario_common/evaluate.py",
    f"{SRC}/mario_common/selfcheck.py",
    f"{SRC}/ppo_sb3/train.py",
    f"{SRC}/ppo_sb3/features.py",
    f"{SRC}/ppo_sb3/selftest.py",
    "public/stages/README.md",
    "public/stages/stage-0-environment/README.md",
    "public/stages/stage-0-environment/ASSETS.md",
    "public/stages/stage-1-baseline/RUN.md",
    "public/stages/stage-2-dqn-vs-ppo/README.md",
    "public/experiments/stage-1-baseline/2026-11-19_baselines-1-1/s0/metrics.csv",
    "public/experiments/stage-1-baseline/2026-11-19_smoke-run/stage1-smoke-cpu/metrics.csv",
    "public/reports/stage-1-baseline/baselines-and-pilot.md",
    "public/reports/final-report-outline.md",
]

# Expected once stages 3-5 land; missing ones are reported, never a failure.
LATER_FILES = [
    f"{SRC}/shaping/rewards.py",
    f"{SRC}/shaping/selfcheck.py",
    f"{SRC}/mario_common/hacking.py",
    f"{SRC}/generalization/evaluate_levels.py",
    f"{SRC}/generalization/selfcheck.py",
    f"{SCRIPTS}/eval_generalization.py",
    f"{SCRIPTS}/analyze_runs.py",
    f"{SCRIPTS}/make_figures.py",
    f"{SCRIPTS}/build_report.py",
    f"{SCRIPTS}/repro_check.py",
    "public/stages/stage-3-reward-shaping/README.md",
    "public/stages/stage-4-generalization/README.md",
    "public/stages/stage-5-report/README.md",
    "public/experiments/stage-2-dqn-vs-ppo/",
    "public/reports/stage-2-dqn-vs-ppo/",
    "public/experiments/stage-3-reward-shaping/",
    "public/reports/stage-3-reward-shaping/",
    "public/reports/stage-4-generalization/",
    "public/reports/final/",
    "public/reports/final/talk/slides.md",
]

# (row name, module, accepts --out, package dir that must exist)
SELFTESTS = [
    ("selftest:baseline_ddqn", "baseline_ddqn.selftest", False, "baseline_ddqn"),
    ("selftest:mario_common", "mario_common.selfcheck", True, "mario_common"),
    ("selftest:shaping", "shaping.selfcheck", False, "shaping"),
    ("selftest:ppo_sb3", "ppo_sb3.selftest", True, "ppo_sb3"),
    ("selftest:generalization", "generalization.selfcheck", True, "generalization"),
]

KEY_PATTERNS = [re.compile(p) for p in (r"sk-ant-[A-Za-z0-9_-]{10,}", r"ANTHROPIC_API_KEY\s*=\s*['\"]\S+",
                                         r"apiKeyHelper")]
ABS_PATH = re.compile(r"(?<![A-Za-z])[A-Za-z]:[\\/]+(Users|courses)[\\/]", re.IGNORECASE)


@dataclass
class Row:
    name: str
    status: str = "PASS"          # PASS / FAIL / WARN / MISS / SKIP / INFO
    detail: str = ""
    seconds: float = 0.0
    log: str = ""
    extra: dict = field(default_factory=dict)


class Checker:
    def __init__(self, repo: Path, out: Path, python: str, timeout: int, device: str):
        self.repo, self.out, self.python, self.timeout, self.device = repo, out, python, timeout, device
        self.rows: list[Row] = []
        (out / "logs").mkdir(parents=True, exist_ok=True)
        self.env = {k: v for k, v in os.environ.items() if k not in ("MARIO_OUT", "MARIO_COMMIT", "PYTHONPATH")}
        self.env.update(PYTHONPATH=str(repo / SRC), PYTHONIOENCODING="utf-8", PYTHONDONTWRITEBYTECODE="1",
                        PYTHONUTF8="1")

    # ---------------------------------------------------------------- helpers
    def add(self, row: Row) -> Row:
        self.rows.append(row)
        print(f"  {row.status:4s}  {row.name:24s} {row.detail}  ({row.seconds:.1f} s)", flush=True)
        return row

    def run(self, name: str, args: list[str], cwd: Path | None = None) -> tuple[int, str, float, str]:
        """Run `python <args>` in the repo; return (exit code, combined output, seconds, log path)."""
        log = self.out / "logs" / (re.sub(r"[^A-Za-z0-9_.-]", "_", name) + ".log")
        t0 = time.perf_counter()
        try:
            p = subprocess.run([self.python, *args], cwd=str(cwd or self.repo), env=self.env,
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=self.timeout,
                               text=True, encoding="utf-8", errors="replace")
            code, text = p.returncode, p.stdout
        except subprocess.TimeoutExpired as e:
            code, text = -999, (e.stdout or "") if isinstance(e.stdout, str) else ""
            text += f"\n[repro_check] TIMEOUT after {self.timeout} s"
        dt = time.perf_counter() - t0
        log.write_text(f"$ {self.python} {' '.join(args)}\n(cwd {cwd or self.repo})\n\n{text}", encoding="utf-8")
        return code, text, dt, str(log)

    @staticmethod
    def tail(text: str, n: int = 1) -> str:
        lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
        return " | ".join(lines[-n:])[:160] if lines else ""

    def exists(self, rel: str) -> bool:
        return (self.repo / rel).exists()

    @staticmethod
    def read_summary(d: Path) -> dict:
        try:
            return json.loads((d / "summary.json").read_text(encoding="utf-8"))
        except Exception:
            return {}

    @staticmethod
    def read_csv(p: Path) -> list[dict]:
        try:
            with open(p, newline="", encoding="utf-8") as f:
                return list(csv.DictReader(f))
        except Exception:
            return []

    # ---------------------------------------------------------------- checks
    def check_git(self) -> None:
        try:
            head = subprocess.run(["git", "-C", str(self.repo), "rev-parse", "HEAD"], capture_output=True,
                                  text=True, timeout=30).stdout.strip()
            dirty = subprocess.run(["git", "-C", str(self.repo), "status", "--porcelain"], capture_output=True,
                                   text=True, timeout=60).stdout.strip().splitlines()
            branch = subprocess.run(["git", "-C", str(self.repo), "rev-parse", "--abbrev-ref", "HEAD"],
                                    capture_output=True, text=True, timeout=30).stdout.strip()
            detail = f"{head[:12] or '?'} ({branch or '?'}), {'clean' if not dirty else f'{len(dirty)} changed path(s)'}"
            self.add(Row("git", "INFO", detail, extra={"commit": head, "branch": branch, "dirty": len(dirty)}))
        except Exception as e:  # git missing is not a reproducibility failure of the code
            self.add(Row("git", "INFO", f"git not available ({type(e).__name__})"))

    def check_files(self) -> None:
        missing = [f for f in CORE_FILES if not self.exists(f)]
        self.add(Row("files:core", "FAIL" if missing else "PASS",
                     f"{len(CORE_FILES) - len(missing)}/{len(CORE_FILES)} present"
                     + (f"; missing: {', '.join(missing)}" if missing else ""), extra={"missing": missing}))
        later_missing = [f for f in LATER_FILES if not self.exists(f)]
        self.add(Row("files:later", "MISS" if later_missing else "PASS",
                     f"{len(LATER_FILES) - len(later_missing)}/{len(LATER_FILES)} present"
                     + (f"; missing: {', '.join(later_missing)}" if later_missing else ""),
                     extra={"missing": later_missing}))

    def check_hygiene(self) -> None:
        root = self.repo / "public" / "project"
        keys, paths = [], []
        for p in sorted(root.rglob("*")):
            if not p.is_file() or "__pycache__" in p.parts or p.suffix not in (".py", ".txt", ".yaml", ".yml",
                                                                               ".json", ".md", ".toml"):
                continue
            if p.resolve() == Path(__file__).resolve():
                continue  # this file names the patterns it looks for
            try:
                text = p.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            rel = p.relative_to(self.repo).as_posix()
            if any(k.search(text) for k in KEY_PATTERNS):
                keys.append(rel)
            for i, line in enumerate(text.splitlines(), 1):
                if ABS_PATH.search(line):
                    paths.append(f"{rel}:{i}")
        status = "FAIL" if keys else ("WARN" if paths else "PASS")
        detail = "no key-like strings, no absolute user paths in public/project/" if status == "PASS" else ""
        if keys:
            detail += f"key-like strings in: {', '.join(keys)}; "
        if paths:
            detail += f"absolute paths: {', '.join(paths[:6])}{' ...' if len(paths) > 6 else ''}"
        self.add(Row("hygiene", status, detail.strip("; "), extra={"keys": keys, "abs_paths": paths}))

    def check_smoke(self) -> None:
        rel = f"{SCRIPTS}/smoke_test.py"
        if not self.exists(rel):
            self.add(Row("smoke_test", "FAIL", "missing"))
            return
        code, text, dt, log = self.run("smoke_test", [rel])
        bad = code != 0 or "FAILED" in text or "finite=False" in text or "finite=True" not in text
        steps = re.search(r"env\s+\S+ obs=\(.*?\)\s+(\d+) steps/s", text)
        detail = (f"env {steps.group(1)} steps/s, loss finite" if steps and not bad else self.tail(text))
        self.add(Row("smoke_test", "FAIL" if bad else "PASS", detail, dt, log))

    def check_selftests(self) -> None:
        for name, mod, takes_out, pkg in SELFTESTS:
            if not (self.repo / SRC / pkg).is_dir() or not self.exists(f"{SRC}/{mod.replace('.', '/')}.py"):
                self.add(Row(name, "SKIP", f"{mod} not in this checkout"))
                continue
            args = ["-m", mod]
            if takes_out:
                args += ["--out", str(self.out / name.replace(":", "_"))]
            code, text, dt, log = self.run(name, args, cwd=self.repo / SRC)
            ok = code == 0 and "Traceback" not in text
            self.add(Row(name, "PASS" if ok else "FAIL",
                         (self.tail(text) if ok else f"exit {code}: {self.tail(text, 2)}"), dt, log))

    def check_baselines(self) -> None:
        rel = f"{SCRIPTS}/eval_baselines.py"
        out = self.out / "baselines"
        code, text, dt, log = self.run("baselines", [rel, "--out", str(out), "--policy", "all", "--episodes", "2",
                                                     "--seed", "0", "--max-steps-per-episode", "2000",
                                                     "--print-every", "0"])
        s = self.read_summary(out)
        pol = s.get("policies", {})
        ok = code == 0 and s.get("status") == "finished" and {"random", "always_right"} <= set(pol)
        ar = pol.get("always_right", {})
        detail = (f"always_right max_x {ar.get('max_x_mean')} return {ar.get('return_mean')}; random max_x "
                  f"{pol.get('random', {}).get('max_x_mean')}" if ok else f"exit {code}: {self.tail(text, 2)}")
        if ok and (ar.get("max_x_mean") != 296 or ar.get("return_mean") != 231.0):
            ok, detail = False, "always_right no longer dies at x = 296 with return 231: " + detail
        self.add(Row("baselines", "PASS" if ok else "FAIL", detail, dt, log))

        # Replay against the committed stage-1 record (first 2 episodes of each policy, seed 0).
        ref = self.read_csv(self.repo / "public/experiments/stage-1-baseline/2026-11-19_baselines-1-1/s0/metrics.csv")
        new = self.read_csv(out / "metrics.csv")
        if not ref or not new:
            self.add(Row("floor-replay", "FAIL" if not new else "SKIP",
                         "no new metrics.csv" if not new else "committed record missing"))
            return
        keys = ("return", "length", "max_x", "flag_get")
        diffs, n = [], 0
        for policy in ("random", "always_right", "always_right_jump"):
            r = [x for x in ref if x["policy"] == policy][:2]
            m = [x for x in new if x["policy"] == policy][:2]
            for a, b in zip(r, m):
                n += 1
                for k in keys:
                    if float(a[k]) != float(b[k]):
                        diffs.append(f"{policy} ep{a['episode']} {k}: record {a[k]} vs now {b[k]}")
        self.add(Row("floor-replay", "FAIL" if diffs or n == 0 else "PASS",
                     f"{n} episodes identical to the stage-1 record (return, length, max_x, flag)"
                     if not diffs and n else "; ".join(diffs[:4]) or "no episodes compared",
                     extra={"diffs": diffs}))

    def _ddqn(self, name: str, out: Path, extra: list[str]) -> tuple[int, str, float, str]:
        return self.run(name, [f"{SCRIPTS}/train_baseline_ddqn.py", "--out", str(out), *extra])

    def check_ddqn(self) -> None:
        out = self.out / "ddqn-tiny"
        code, text, dt, log = self._ddqn("ddqn-tiny", out, ["--episodes", "2", "--max-steps-per-episode", "300",
                                                             "--burnin", "100", "--seed", "0",
                                                             "--device", self.device, "--print-every", "0"])
        s, rows = self.read_summary(out), self.read_csv(out / "metrics.csv")
        learned = any((r.get("mean_loss") or "").strip() for r in rows)
        ok = code == 0 and s.get("status") == "finished" and len(rows) == 2 and learned
        detail = (f"2 episodes, {s.get('totals', {}).get('steps', '?')} steps, losses logged, status finished"
                  if ok else f"exit {code}, status {s.get('status')}, rows {len(rows)}, loss logged {learned}: "
                             f"{self.tail(text)}")
        self.add(Row("ddqn-tiny", "PASS" if ok else "FAIL", detail, dt, log))

        # Replay of the committed CPU smoke record (stage-1 RUN.md section 2, CPU form).
        ref = self.read_csv(self.repo / "public/experiments/stage-1-baseline/2026-11-19_smoke-run/stage1-smoke-cpu/metrics.csv")
        out2 = self.out / "ddqn-replay"
        code, text, dt, log = self._ddqn("ddqn-replay", out2, ["--device", "cpu", "--episodes", "1",
                                                                "--max-steps-per-episode", "100", "--burnin", "50",
                                                                "--seed", "0", "--print-every", "0"])
        new = self.read_csv(out2 / "metrics.csv")
        if not ref:
            self.add(Row("ddqn-replay", "SKIP", "committed record missing", dt, log))
        elif code != 0 or not new:
            self.add(Row("ddqn-replay", "FAIL", f"exit {code}: {self.tail(text)}", dt, log))
        else:
            a, b = ref[0], new[0]
            diffs = [f"{k} {a[k]} vs {b[k]}" for k in ("steps", "return", "length", "max_x", "flag_get")
                     if float(a[k]) != float(b[k])]
            for k in ("mean_loss", "mean_q", "epsilon"):
                x, y = float(a[k]), float(b[k])
                if not math.isclose(x, y, rel_tol=1e-4, abs_tol=1e-6):
                    diffs.append(f"{k} {a[k]} vs {b[k]}")
            self.add(Row("ddqn-replay", "FAIL" if diffs else "PASS",
                         "; ".join(diffs) if diffs else
                         f"identical to the committed record (return {b['return']}, max_x {b['max_x']}, "
                         f"loss {b['mean_loss']})", dt, log, extra={"diffs": diffs}))

        # STOP file present at the start: the run must stop cleanly.
        out3 = self.out / "ddqn-stop"
        out3.mkdir(parents=True, exist_ok=True)
        (out3 / "STOP").write_text("", encoding="utf-8")
        code, text, dt, log = self._ddqn("ddqn-stop", out3, ["--episodes", "2", "--max-steps-per-episode", "300",
                                                              "--burnin", "100", "--seed", "0", "--device",
                                                              self.device, "--stop-check-every", "10",
                                                              "--print-every", "0"])
        s = self.read_summary(out3)
        ok = code == 0 and s.get("status") == "stopped"
        self.add(Row("ddqn-stop", "PASS" if ok else "FAIL",
                     f"status stopped, exit 0, stop_reason {s.get('stop_reason')}" if ok
                     else f"exit {code}, status {s.get('status')}: {self.tail(text)}", dt, log))

    def check_ppo(self) -> None:
        out = self.out / "ppo-tiny"
        code, text, dt, log = self.run("ppo-tiny", [f"{SCRIPTS}/train_ppo.py", "--out", str(out), "--seed", "0",
                                                    "--total-steps", "1024", "--n-envs", "2", "--n-steps", "128",
                                                    "--batch-size", "64", "--n-epochs", "2", "--eval-every", "512",
                                                    "--eval-episodes", "1", "--eval-max-steps", "200",
                                                    "--device", self.device, "--print-every", "0"])
        s = self.read_summary(out)
        ev = self.read_csv(out / "eval.csv")
        ok = code == 0 and s.get("status") == "finished" and (out / "metrics.csv").exists() and len(ev) >= 1
        self.add(Row("ppo-tiny", "PASS" if ok else "FAIL",
                     f"status finished, {len(self.read_csv(out / 'metrics.csv'))} training episodes, "
                     f"{len(ev)} eval rows" if ok else
                     f"exit {code}, status {s.get('status')}, eval rows {len(ev)}: {self.tail(text, 2)}", dt, log))

    def check_analyze(self) -> None:
        rel = f"{SCRIPTS}/analyze_runs.py"
        if not self.exists(rel):
            self.add(Row("analyze_runs", "SKIP", "analyze_runs.py not in this checkout"))
            return
        runs = [d for d in (self.out / "ddqn-tiny", self.out / "ppo-tiny") if (d / "metrics.csv").exists()]
        if not runs:
            self.add(Row("analyze_runs", "SKIP", "no tiny run to analyze"))
            return
        out = self.out / "analyze"
        code, text, dt, log = self.run("analyze_runs", [rel, "--out", str(out), *map(str, runs)])
        ok = code == 0 and (out / "comparison.csv").exists()
        self.add(Row("analyze_runs", "PASS" if ok else "FAIL",
                     f"comparison.csv over {len(runs)} run(s)" if ok else f"exit {code}: {self.tail(text, 2)}",
                     dt, log))

    def check_figures(self) -> None:
        rel = f"{SCRIPTS}/make_figures.py"
        if not self.exists(rel):
            self.add(Row("make_figures", "SKIP", "make_figures.py not in this checkout"))
            return
        code, text, dt, log = self.run("make_figures", [rel, "--help"])
        self.add(Row("make_figures", "PASS" if code == 0 else "FAIL",
                     "--help exits 0 (full regeneration: run it into a scratch dir and diff)" if code == 0
                     else f"exit {code}: {self.tail(text, 2)}", dt, log))

    # ---------------------------------------------------------------- report
    def report(self, started: str, quick: bool) -> int:
        fails = [r for r in self.rows if r.status == "FAIL"]
        width = max(len(r.name) for r in self.rows)
        print("\n" + "=" * 100)
        print(f"Reproducibility check  repo={self.repo}")
        print(f"python={self.python}  device={self.device}  out={self.out}")
        print("-" * 100)
        print(f"{'check':{width}s}  status  seconds  detail")
        for r in self.rows:
            print(f"{r.name:{width}s}  {r.status:6s}  {r.seconds:7.1f}  {r.detail}")
        print("-" * 100)
        counts = {s: sum(r.status == s for r in self.rows) for s in ("PASS", "FAIL", "WARN", "MISS", "SKIP", "INFO")}
        verdict = "FAIL" if fails else "PASS"
        print(f"OVERALL {verdict}: " + ", ".join(f"{v} {k}" for k, v in counts.items() if v))
        data = {"started_at": started, "finished_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "repo": str(self.repo), "python": self.python, "device": self.device, "quick": quick,
                "overall": verdict, "counts": counts, "rows": [asdict(r) for r in self.rows]}
        (self.out / "repro_report.json").write_text(json.dumps(data, indent=2), encoding="utf-8")
        md = ["# Reproducibility check", "", f"- Repo: `{self.repo}`", f"- Started: {started}",
              f"- Python: `{self.python}`, device for tiny runs: {self.device}", f"- Overall: **{verdict}**", "",
              "| Check | Status | Seconds | Detail |", "|---|---|---|---|"]
        md += [f"| {r.name} | {r.status} | {r.seconds:.1f} | {r.detail.replace('|', '/')} |" for r in self.rows]
        (self.out / "repro_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
        print(f"report: {self.out / 'repro_report.md'}")
        return 1 if fails else 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--repo", default=str(Path(__file__).resolve().parents[3]),
                   help="checkout to check (default: the repo this script is in)")
    p.add_argument("--out", default=None, help="scratch folder for all outputs (default: a new temp folder)")
    p.add_argument("--python", default=sys.executable, help="interpreter for the child checks (the project venv)")
    p.add_argument("--device", choices=["cpu", "cuda", "auto"], default="cpu",
                   help="device for the tiny DDQN/PPO runs (cpu: machine-independent; the replay check is always cpu)")
    p.add_argument("--timeout", type=int, default=1200, help="seconds per child check")
    p.add_argument("--quick", action="store_true", help="files, hygiene and self-tests only (no runs)")
    p.add_argument("--skip-smoke", action="store_true", help="skip smoke_test.py (it benchmarks the GPU)")
    p.add_argument("--clean", action="store_true", help="delete --out at the end (logs included)")
    a = p.parse_args(argv)

    repo = Path(a.repo).resolve()
    if not (repo / "public" / "project").is_dir():
        print(f"not a Mario-RL checkout: {repo}", file=sys.stderr)
        return 2
    out = Path(a.out).resolve() if a.out else Path(tempfile.mkdtemp(prefix="mario_repro_"))
    if out == repo or repo in out.parents:
        print("--out must be outside the checked repo (the check never writes into it)", file=sys.stderr)
        return 2
    out.mkdir(parents=True, exist_ok=True)
    started = datetime.now(timezone.utc).isoformat(timespec="seconds")
    print(f"repro_check: {repo} -> {out}", flush=True)

    c = Checker(repo, out, a.python, a.timeout, a.device)
    c.check_git()
    c.check_files()
    c.check_hygiene()
    if not a.skip_smoke and not a.quick:
        c.check_smoke()
    c.check_selftests()
    if not a.quick:
        c.check_baselines()
        c.check_ddqn()
        c.check_ppo()
        c.check_analyze()
    c.check_figures()
    code = c.report(started, a.quick)
    if a.clean:
        shutil.rmtree(out, ignore_errors=True)
    return code


if __name__ == "__main__":
    sys.exit(main())
