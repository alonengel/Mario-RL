"""Master table, the missing cells. Evaluation only, CPU, resumable (one CSV per job, like eval_recolor.py).

    python -I public/project/scripts/eval_master_table.py                       # everything below
    python -I public/project/scripts/eval_master_table.py --list                # networks found / missing + sha256
    python -I public/project/scripts/eval_master_table.py --only viet,repro --episodes 1 --out <scratch>

Cells (protocol for every job: 30 episodes, seed 1000, eps 0.05, mixed start 0-30, 2,000-step cap; score = mean max_x;
PPO: deterministic ("top", the headline) and sampled; hybrid and vietnh1009: argmax):
  A1 b2_next     the 9 B2 next-state-code networks (3 encoders x 3 PPO seeds), 1-1 dark sky
  A2 hybrid      the 3 DDQN+PPO hybrid pairs, beta 0.5 (scales from the b3 record's chosen_beta.json), 1-1 dark sky
  A3 levels22    the 7 22-level networks (many22 / color22: simple7, many22-b12: complex12), 1-1 dark sky
  A4 viet        vietnh1009's 1-1 network (its own preprocessing, 7 buttons), 1-1 dark sky
  B  viet        the same network, plain, on the 7 stage-8 test levels, with eval_same_noise.py's disturbances
  B7 viet7       the same, but with 7-button disturbances (as our simple7 agents and the simple7 random reference)
  check repro    reproductions of recorded numbers (episode by episode) + a color control == plain check
"Dark sky" = innovation_eval.recolor's dark_sky: the 1-1 sky color (104, 136, 252) -> black on the RGB emulator frame,
before each network's own preprocessing (innovation_eval.master_table). Finished jobs are skipped on a rerun;
a CSV appears only when its job is complete (temp file + rename). At the end: repro.csv and summary.csv in --out.
Each button set runs in its own worker pool (the set is fixed when a worker imports the game, action_set.py).
"""
import argparse
import csv
import hashlib
import json
import os
import statistics
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))

from innovation_eval import EPISODES, NETWORKS, PROTOCOL, TEST_SEED, cpu_only, find_network, read_csv, run_jobs  # noqa: E402

PUBLIC = SRC.parents[1]
PROJECT = NETWORKS.parents[1]                       # A:/courses/reinforcement learning/project
OUT = PROJECT / "runs" / "master-table"
EXP7 = PUBLIC / "experiments" / "stage-7-innovation"
B3 = EXP7 / "2026-12-07_b3-hybrid"
TEST_LEVELS = ("2-1", "3-3", "4-2", "5-1", "6-2", "6-4", "7-1")   # stage 8 test levels (5-1 is one here)
FAMILIES = ("b2_next", "hybrid", "levels22", "viet", "repro")
ACTION_SETS = ("right2", "simple7", "complex12")
BETA = 0.5
# the same pairs as scripts/eval_hybrid.py PAIRS
PAIRS = {f"s{i}": (f"2026-11-26_stage6-and-ppo-tuning/s6_ppo_nr_s{i}",
                   f"2026-11-30_groups-1-3/ddqn_nstep3_dueling_s{i}") for i in range(3)}


def sha256(path: Path) -> str:
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def stage8_network(name: str) -> dict:
    """runs/stage-8-levels/ppo-<name>/checkpoint_final.zip, checked against final-networks.sha256 (16-hex prefixes)."""
    root = PROJECT / "runs" / "stage-8-levels"
    path = root / f"ppo-{name}" / "checkpoint_final.zip"
    if not path.is_file():
        return {"path": None, "info": "not found"}
    got, want = sha256(path), None
    sums = root / "final-networks.sha256"
    if sums.is_file():
        for line in sums.read_text(encoding="utf-8-sig").splitlines():
            if line.strip() and line.replace("\\", "/").rstrip().endswith(f"ppo-{name}/checkpoint_final.zip"):
                want = line.split("*")[0].strip().lower()
    if want and not got.startswith(want):
        raise ValueError(f"{path}: sha256 {got} does not start with {want} (final-networks.sha256)")
    return {"path": path, "sha256": got, "info": "verified (final-networks.sha256)" if want else "no checksum on file"}


def plain_file(path: Path) -> dict:
    if not path.is_file():
        return {"path": None, "info": "not found"}
    return {"path": path, "sha256": sha256(path), "info": "no checksum on file"}


def node_network(run: str) -> dict:
    path, info = find_network(NETWORKS, run)
    return {"path": path, "sha256": info, "info": "verified (SHA256SUMS.txt)"} if path else {"path": None, "info": info}


def find_networks() -> list[dict]:
    """Every network the jobs need: family, group, network, kind, actions + path/sha256/info (+ ddqn/scale)."""
    nets = []
    for tag in ("", "-e1", "-e2"):          # A1: encoder e0 (no tag), e1, e2 x PPO seeds 0-2
        for s in range(3):
            name = f"ppo-enc-next{tag}_nr_1-1_s{s}"
            p = PROJECT / "runs" / "stage-7-innovation" / "b2-main" / name / "checkpoint_final.zip"
            nets.append({"family": "b2_next", "group": "b2_next", "network": name, "kind": "ppo", "actions": "right2",
                         **plain_file(p)})
    beta = json.loads((B3 / "chosen_beta.json").read_text(encoding="utf-8"))
    if beta["beta"] != BETA:
        raise ValueError(f"{B3 / 'chosen_beta.json'}: beta {beta['beta']}, expected {BETA}")
    for pair, (ppo_run, ddqn_run) in PAIRS.items():
        ppo, ddqn = node_network(ppo_run), node_network(ddqn_run)
        ok = ppo["path"] is not None and ddqn["path"] is not None
        nets.append({"family": "hybrid", "group": "hybrid_b0.5", "network": f"hybrid_b0.5_{pair}", "kind": "hybrid",
                     "actions": "right2", "path": ppo["path"] if ok else None, "ddqn": ddqn["path"],
                     "scale": beta["scales"][pair],
                     "sha256": f"{ppo.get('sha256', '?')}+{ddqn.get('sha256', '?')}",
                     "info": "verified (SHA256SUMS.txt)" if ok else f"ppo: {ppo['info']}; ddqn: {ddqn['info']}"})
    for name in ("many22_s0", "many22_s1", "many22_s2", "color22_s0", "color22_s1", "color22_s2", "many22-b12_s0"):
        nets.append({"family": "levels22", "group": name.split("_")[0].replace("-", "_"), "network": f"ppo-{name}",
                     "kind": "ppo", "actions": "complex12" if "b12" in name else "simple7", **stage8_network(name)})
    nets.append({"family": "viet", "group": "viet_1_1", "network": "viet_1_1", "kind": "viet", "actions": "right2",
                 **plain_file(PROJECT / "researchers" / "viet" / "1_1.pt")})
    nets.append({"family": "viet", "group": "viet7_1_1", "network": "viet7_1_1", "kind": "viet7", "actions": "simple7",
                 **plain_file(PROJECT / "researchers" / "viet" / "1_1.pt")})
    nets.append({"family": "repro", "group": "ppo_g09", "network": "ppo_g09_s10", "kind": "ppo", "actions": "right2",
                 **node_network("2026-11-28_unattended-part4/ppo-g09-lr0.00025-b128_rs15_1-1_s10")})
    return nets


# --- reproduction checks: (network, mode, condition, level) -> recorded episodes + the reported number -------------
REPRO = [
    {"network": "viet_1_1", "mode": "deterministic", "condition": "plain", "level": "1-1", "nominal": 1918.9,
     "ref": PUBLIC / "experiments/stage-8-levels/2026-12-08_researchers/episodes_same_noise.csv",
     "where": {"kind": "viet", "model": "1_1", "level": "1-1", "cond": "ours"}},
    {"network": "hybrid_b0.5_s0", "mode": "greedy", "condition": "plain", "level": "1-1", "nominal": 1973,
     "ref": B3 / "jobs/seed1000__1-1__s0__beta0.5.csv", "where": {}},
    {"network": "ppo-enc-next_nr_1-1_s0", "mode": "deterministic", "condition": "plain", "level": "1-1", "nominal": 1862,
     "ref": EXP7 / "2026-12-08_b2-encoders/episodes.csv",
     "where": {"state": "next", "seed": "0", "policy_mode": "deterministic", "level": "1-1"}},
    {"network": "ppo_g09_s10", "mode": "deterministic", "condition": "dark_sky", "level": "1-1", "nominal": 706.4,
     "ref": EXP7 / "2026-12-07_b0-recolor/jobs/dark_sky__ppo-g09-lr0.00025-b128_rs15_1-1_s10__deterministic.csv",
     "where": {}},
    # the recolor wrapper on a color network, changing nothing, must equal the unmodified env
    {"network": "ppo-color22_s0", "mode": "deterministic", "condition": "control", "level": "1-1", "nominal": None,
     "ref": "job:plain__1-1__ppo-color22_s0__deterministic.csv", "where": {}},
]


def plan_jobs(nets: list[dict], out: Path, episodes: int) -> list[dict]:
    by_name = {n["network"]: n for n in nets}
    specs = []                              # (net, mode, condition, level, cell)
    for n in nets:
        modes = {"ppo": ["deterministic", "sampled"], "hybrid": ["greedy"], "viet": ["deterministic"], "viet7": ["deterministic"]}[n["kind"]]
        if n["family"] == "repro":
            continue
        if n["kind"] == "viet7":                         # test levels only (B7)
            specs += [(n, "deterministic", "plain", lv, "B7") for lv in TEST_LEVELS]
            continue
        for m in modes:
            specs.append((n, m, "dark_sky", "1-1", {"b2_next": "A1", "hybrid": "A2", "levels22": "A3", "viet": "A4"}[n["family"]]))
        if n["family"] == "viet":
            specs += [(n, "deterministic", "plain", lv, "B") for lv in TEST_LEVELS]
    for r in REPRO:
        specs.append((by_name[r["network"]], r["mode"], r["condition"], r["level"], "check"))
        if str(r["ref"]).startswith("job:"):
            specs.append((by_name[r["network"]], r["mode"], "plain", r["level"], "check"))
    jobs, seen = [], set()
    for n, mode, cond, level, cell in specs:
        key = (n["network"], mode, cond, level)
        if key in seen:
            continue
        seen.add(key)
        jobs.append({"cell": cell, "family": "repro" if cell == "check" else n["family"], "group": n["group"],
                     "network": n["network"], "kind": n["kind"], "actions": n["actions"], "mode": mode,
                     "condition": cond, "level": level, "sha256": n.get("sha256", ""), "path": n["path"],
                     "ddqn": n.get("ddqn"), "scale": n.get("scale"), "episodes": episodes,
                     "csv": out / "jobs" / f"{cond}__{level}__{n['network']}__{mode}.csv"})
    return jobs


def evaluate_job(job: dict) -> list[dict]:
    from mario_common.evaluate import evaluate

    got = os.environ.get("MARIO_ACTIONS", "right2")
    if got != job["actions"]:
        raise RuntimeError(f"worker has button set {got}, job needs {job['actions']}")
    cond, level = job["condition"], job["level"]
    kw = dict(episodes=job["episodes"], seed=TEST_SEED, **PROTOCOL)
    extra = None
    if job["kind"] in ("viet", "viet7"):
        from innovation_eval.master_table import load_viet_policy, make_viet_env

        n7 = job["kind"] == "viet7"
        pol = load_viet_policy(job["path"], offset=0 if n7 else 2)
        res = evaluate(pol, make_env_fn=lambda: make_viet_env(level, cond, noise7=n7), **kw)
    else:
        from innovation_eval.master_table import recolored_env

        if job["kind"] == "hybrid":
            from innovation_eval.hybrid import HybridPolicy

            pol = HybridPolicy(job["path"], job["ddqn"], BETA, job["scale"])
            obs_type, extra = "pixels", pol.stats
        else:
            from generalization.loaders import load_checkpoint

            pol = load_checkpoint(job["path"], "cpu", ppo_mode=job["mode"])
            pol.begin_eval(TEST_SEED)
            obs_type = pol.obs_type
        res = evaluate(pol, make_env_fn=lambda: recolored_env(cond, level, obs_type),
                       on_episode_start=pol.on_episode_start, **kw)
    common = {k: job[k] for k in ("cell", "group", "network", "mode", "condition", "level", "actions", "sha256")}
    return [{**common, **r, **(extra[i] if extra else {})} for i, r in enumerate(res["rows"])]


def mean(xs):
    return sum(xs) / len(xs)


def repro_report(jobs: list[dict], out: Path) -> list[dict]:
    """Episode-by-episode comparison of each finished repro job with its recorded episodes (first n episodes)."""
    by_key = {(j["network"], j["mode"], j["condition"], j["level"]): j for j in jobs}
    rows = []
    for r in REPRO:
        j = by_key.get((r["network"], r["mode"], r["condition"], r["level"]))
        if j is None or not Path(j["csv"]).is_file():
            continue
        got = [int(x["max_x"]) for x in read_csv(j["csv"])]
        ref_path = out / "jobs" / r["ref"][4:] if str(r["ref"]).startswith("job:") else Path(r["ref"])
        if not ref_path.is_file():
            continue
        ref = [int(float(x["max_x"])) for x in read_csv(ref_path) if all(x[k] == v for k, v in r["where"].items())]
        same = got == ref[:len(got)]
        rows.append({"network": r["network"], "mode": r["mode"], "condition": r["condition"], "level": r["level"],
                     "episodes": len(got), "mean": round(mean(got), 2), "recorded_mean_same_episodes":
                     round(mean(ref[:len(got)]), 2), "reported": r["nominal"] if r["nominal"] is not None else "",
                     "episodes_identical": same, "reference": str(ref_path)})
        reported = "" if r["nominal"] is None else f", reported {r['nominal']}"
        print(f"REPRO {'OK  ' if same else 'FAIL'} {r['network']} {r['mode']} {r['condition']} {r['level']}: "
              f"{mean(got):.1f} (recorded {mean(ref[:len(got)]):.1f} on the same {len(got)} episodes{reported})")
    if rows:
        write_rows(out / "repro.csv", rows)
    return rows


def write_rows(path: Path, rows: list[dict]) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, path)


def summary(jobs: list[dict], out: Path) -> None:
    cells: dict[tuple, dict[str, list[int]]] = {}
    for j in jobs:
        if Path(j["csv"]).is_file():
            key = (j["cell"], j["group"], j["mode"], j["level"], j["condition"])
            cells.setdefault(key, {})[j["network"]] = [int(x["max_x"]) for x in read_csv(j["csv"])]
    expected = {}
    for j in jobs:
        expected.setdefault((j["cell"], j["group"], j["mode"], j["level"], j["condition"]), set()).add(j["network"])
    rows = []

    def row(key, per):
        cell, group, mode, level, cond = key
        ms = [mean(v) for v in per.values()]
        rows.append({"cell": cell, "group": group, "mode": mode, "level": level, "condition": cond,
                     "mean": round(mean(ms), 1), "sd_over_networks": round(statistics.stdev(ms), 1) if len(ms) > 1 else "",
                     "n_networks": len(ms), "n_networks_planned": len(expected.get(key, ())) or len(ms),
                     "episodes_per_network": ";".join(sorted({str(len(v)) for v in per.values()})),
                     "per_network": ";".join(f"{n}={mean(v):.1f}" for n, v in sorted(per.items()))})

    for key in sorted(cells):
        row(key, cells[key])
    # B: the mean over the 7 test levels too (when all 7 are done)
    for bc, grp in (("B", "viet_1_1"), ("B7", "viet7_1_1")):
        test = {k: v for k, v in cells.items() if k[0] == bc}
        if len(test) == len(TEST_LEVELS):
            nets = {n for v in test.values() for n in v}
            per = {n: [x for v in test.values() for x in v[n]] for n in nets}
            row((bc, grp, "deterministic", "test7_mean", "plain"), per)
            rows[-1]["mean"] = round(mean([mean(v[grp]) for v in test.values()]), 1)
            rows[-1]["per_network"] = "mean of the 7 level means"
    if rows:
        write_rows(out / "summary.csv", rows)
        print(f"summary: {len(rows)} rows -> {out / 'summary.csv'}")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--episodes", type=int, default=EPISODES, help="only for tests, with another --out")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--only", default="", help=f"comma list of families {FAMILIES} or groups")
    p.add_argument("--list", action="store_true", help="only show the networks (found / missing, sha256)")
    a = p.parse_args()
    if a.episodes != EPISODES and a.out.resolve() == OUT.resolve():
        p.error("--episodes other than 30 needs another --out")
    cpu_only()
    nets = find_networks()
    missing = [n for n in nets if n["path"] is None]
    for n in nets:
        print(f"{'ready  ' if n['path'] else 'MISSING'} {n['family']:9} {n['network']:28} {n['actions']:9} "
              f"{n.get('sha256', '')} {n['info']}")
    print(f"networks: {len(nets) - len(missing)} ready, {len(missing)} missing", flush=True)
    if a.list:
        return 0
    only = {s for s in a.only.split(",") if s}
    jobs = [j for j in plan_jobs([n for n in nets if n["path"] is not None], a.out, a.episodes)
            if not only or j["family"] in only or j["group"] in only or j["network"] in only]
    if not jobs:
        print("no jobs selected")
        return 1
    failed = 0
    for acts in ACTION_SETS:   # one pool per button set: workers import the game with MARIO_ACTIONS fixed
        sub = sorted((j for j in jobs if j["actions"] == acts), key=lambda j: (j["mode"] == "sampled", j["csv"].name))
        if sub:
            os.environ["MARIO_ACTIONS"] = acts
            print(f"--- {acts}: {len(sub)} jobs", flush=True)
            failed += run_jobs(evaluate_job, sub, a.episodes, a.workers)
    rep = repro_report(jobs, a.out)
    summary(jobs, a.out)
    bad = [r for r in rep if not r["episodes_identical"]]
    print(f"finished: {failed} failed, {len(bad)} repro mismatches, {len(missing)} networks missing")
    return int(failed > 0 or bool(bad))


if __name__ == "__main__":
    sys.exit(main())
