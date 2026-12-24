"""Master table, the missing cells. Evaluation only, CPU, resumable (one CSV per job, like eval_recolor.py).

    python -I public/project/scripts/eval_master_table.py                       # everything below
    python -I public/project/scripts/eval_master_table.py --list                # networks found / missing + sha256
    python -I public/project/scripts/eval_master_table.py --plan                # jobs done / to run per family
    python -I public/project/scripts/eval_master_table.py --report-to <dir>     # repro + summary only, no jobs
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
  F  fill        the remaining table gaps (added 2026-12-10; --only fill):
                 viet_1_1 on 1-3 (+ 1-2 as a repro of the recorded 387); the 22-level networks on 1-2 / 1-3
                 (trained there); compression (b2_next), hybrid, PPO on 6 levels and map DDQN (J2, once its
                 networks are downloaded) on the 7 test levels; the WSP repair network (Alon's J3 step 1) and its
                 unedited base, plain + dark sky on 1-1 / 1-2 / 1-3 / test levels; the box solver (B4 fine
                 tables, reads RAM) dark sky 1-1 + 1-2 / 1-3 / test levels, with its fallback-layer shares
                 summary.csv gets test7 rows for F: mean over the 7 levels of (agent / random with the same buttons)
  G  b12         every finished 12-button run of the J9 queue (runs/j9-twelve-buttons; added 2026-12-16; --only b12):
                 plain on 1-1 / 1-2 / 1-3 / the 7 test levels + dark sky 1-1. PPO: "top" only. New runs are picked up
                 on the next call. Table solvers on pictures have their own scorer (eval_embed_tabular.py).
                 test7 rows as for F, plus test7_distance (mean max_x): ratios of different button sets can't be
                 compared, because random play with 12 buttons is weaker
                 Also the 3 DDQN + PPO pairs with 12 buttons (hybrid-b12), once eval_hybrid.py has chosen beta, and
                 the AI repair networks of J9w (wsp-opus-b12; added 2026-12-17).
  H  buttons     finished 2- and 7-button agents without test7 scores (basic DDQN, DDQN n3 + dueling, PPO with reward
                 scaling, picture PPO on 1-1 for 10M steps), same cells as G; --only buttons (added 2026-12-16)
  I  colors      the 12-button agents that see the picture, on 1-1 with B0's other recolorings (inverted, 1-2 palette,
                 brightness x0.8); --only colors (added 2026-12-17). Map agents and the box solver never see colors
  J  goals       the separate-goals runs (runs/stage-10-goals), same cells as G; --only goals (added 2026-12-18)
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

import action_set  # noqa: E402
from innovation_eval import (EPISODES, NETWORKS, PROTOCOL, TEST_SEED, cpu_only, find_network, is_done,  # noqa: E402
                             read_csv, run_jobs)

PUBLIC = SRC.parents[1]
PROJECT = NETWORKS.parents[1]                       # A:/courses/reinforcement learning/project
OUT = PROJECT / "runs" / "master-table"
EXP7 = PUBLIC / "experiments" / "stage-7-innovation"
B3 = EXP7 / "2026-12-07_b3-hybrid"
TEST_LEVELS = ("2-1", "3-3", "4-2", "5-1", "6-2", "6-4", "7-1")   # stage 8 test levels (5-1 is one here)
FAMILIES = ("b2_next", "hybrid", "levels22", "viet", "repro", "fill", "b12", "buttons", "colors", "goals")
GOAL_RUNS = PROJECT / "runs" / "stage-10-goals"   # separate goals: one folder per run, ddqn-goals-<arm>-b12_s<seed>
MORE_COLORS = ("inverted", "palette_1-2", "brightness_0.8")   # dark_sky is in G already
RANDOM_REF = PROJECT / "runs" / "stage-8-levels" / "random-ref"       # <actions>/metrics.csv (30 eps per level)
COMMS = PROJECT / "Mario-RL-comms" / "alon" / "compute" / "results" / "to-baruh"
J3 = NETWORKS / "2026-12-09_j3-weight-editing-rebuilt"   # rebuilt from base + edits.py, file sha256 = the pilot's
B12 = PROJECT / "runs" / "j9-twelve-buttons"   # J9: one folder per run, <group>_s<seed>
B12_HYBRID = PROJECT / "runs" / "j9-scores" / "hybrid" / "chosen_beta.json"   # eval_hybrid.py --actions complex12
B12_PAIRS = PROJECT / "node-networks" / "b12-pairs"
B12_HYBRID_GRID = PROJECT / "runs" / "j9-scores" / "hybrid-grid" / "chosen_beta.json"   # the same with the map: ppo-grid-nr + ddqn-grid-n3duel
B12_PAIRS_GRID = PROJECT / "node-networks" / "b12-pairs-grid"
B12_RULES = PROJECT / "runs/weight-editing/2026-12-15_c2-references-b12/final-hazard/checkpoint_final.pt"   # our own three rules, by hand
B12_RULES_SHA = "4f42b1e381bce5a52b01409a689c6bb16dfaa17fc4a6e7ce5b1734a91df81b06"
B12_AI = PROJECT / "node-networks" / "b12-ai"       # J9w: the final networks of the AI repair sessions, 12 buttons
B12_OPUS = {"o12-1": "16e693b3e579057aca6b15dba9999151234d026329a8a924d2863a036bf8c31a",   # release j9w-opus-networks-b12
            "o12-2": "dc955c23ad9e80627559ba882f2fdb0b5e8b3879ffb8935032806831f21b4038",   # (o12-3 is void: no edit)
            "o12-4": "3066f0fb698678b103dbd6d6b4b1ea861e3f9eb531ecc1e1b3c6decc7eed1039"}
B12_FABLE = {   # J9w, Fable part (Drive, 2026-12-18): attempt -> (group, SHA-256 in its SHA256SUMS.txt and final summary)
    "p12": ("wsp-pilot-b12", "e754b595ae09b2fa45ec2a50ae2dfd2dc5728cd9b93d5c410b4edb936a8d3ced"),
    "f12-1": ("wsp-fable-b12", "b77b927cd72fb0882f4dc70f471f1faf6a81101caef360cd08279051af2fc23b"),
    "f12-2": ("wsp-fable-b12", "0d38cd191a25a4c798b406b3434c2b75a4c250bd73e54cc9f554534811fb6c15"),
    "f12-3": ("wsp-fable-b12", "48de81dc5ca8735a194d1da91b4181d71e96e7965c273b4851d9c78ec5858bb7"),
    "z12-1": ("wsp-zero-b12", "1c1530240ed9fea910b87f4073dde48bdc1a490b11907abfab35302f55f5a80b"),
    "z12-2": ("wsp-zero-b12", "8fb254217acda02e0fb5be473919260d5dfc55c3774629e667d089ac7814acbc"),   # J11, Drive 2026-12-22
    "z12-3": ("wsp-zero-b12", "181c74309f3a1a65d5f30ed1a98d6d8bd0bb6cc3497cc736fee3833d02701084"),
    "fm12-1": ("wsp-fable-map-b12", "b6f6da30f63e0179f0e0594e323b2badee7bfeb0be22dd75d314ba8423902d46"),   # J13: Fable repairs of the map agent, Drive 2026-12-22
    "fm12-2": ("wsp-fable-map-b12", "02d25f94bab7f3db50c9a3d37b084a47313ca402cb04110c898c5bcf9ae2110e"),
    "fm12-3": ("wsp-fable-map-b12", "7f299485dbeed077093196bf29526cc1c9ffb6a370ba172f59d72f440ef02ad3"),
    "zc12-1": ("wsp-zero-code-b12", "da19cbeb9b1a5887832243f4498f44bf881dc8f004b62148fa6ff708c73f062c"),   # J14: Fable writes on our compression, Drive 2026-12-23
    "zc12-2": ("wsp-zero-code-b12", "c501fd7188d1152798bceac020067d4810aabd1effa6fbc1b0c21b04d6e0485d"),
    "zc12-3": ("wsp-zero-code-b12", "25e9303639dea0ce7081977f672a761df6f782668757ce3e4b2852a2914a3f65"),
}
B12_OPUS_ZERO = {   # write from zero with Opus 5.5 (sessions 1 and 2: Baruh's PC; 3: J10, not there yet): hash = its final summary
    "zo12-1": "dd0274272bb5459306a8a4642773fd14438da5748d0e251cdb31b1872389eadd",
    "zo12-2": "184fd0af1c0d4f2c94a0d0b6e11e6426a9fffaa12174fe2132ebd2c7c6a401e0"}
B12_FILES = {"ppo": "checkpoint_final.zip", "ddqn": "checkpoint_final.pt", "cells": "table_final.npz"}
B4 = PROJECT / "runs" / "stage-7-innovation" / "b4"
C1 = NETWORKS / "2026-12-11_j3-c1-opus"   # J3 C1: three weight-editing attempts; hashes = its SHA256SUMS.txt
C1_ATTEMPTS = ("attempt1-a2", "attempt2-a3", "attempt3-a4")
CF = NETWORKS / "2026-12-12_j3-c1-fable"   # J3 Fable round: C1 again on claude-fable-5-2; hashes = its SHA256SUMS.txt
CF_ATTEMPTS = ("attempt1-a5", "attempt2-a6", "attempt3-a7")
C3 = NETWORKS / "2026-12-11_j3-c3"        # J3 C3: edit then train, 200k steps; hashes = its SHA256SUMS.txt
C3_RUNS = tuple(f"c3_{arm}_s{s}" for arm in ("agent", "base", "random") for s in (100, 101, 102))
CZ = NETWORKS / "2026-12-14_j3z-write-from-zero"   # J3z: a network written from zero; hash = its SHA256SUMS.txt
CZ_REFS = PROJECT / "runs" / "weight-editing" / "2026-12-13_c2-references"   # our hand-written hop and hazard
CZ_FILES = {"wsp_zero": CZ / "attempt-z1" / "final-agent", "ref_hop": CZ_REFS / "final-hop",
            "ref_hazard": CZ_REFS / "final-hazard",
            "wsp_zero_z2": CZ / "attempt-z2" / "final-agent", "wsp_zero_z3": CZ / "attempt-z3" / "final-agent"}   # J3z2, 2026-12-18
# pinned sha256 for files without a SHA256SUMS.txt (fill family)
# B4 hashes: taken 2026-12-10 from runs/stage-7-innovation/b4; that these are the recorded networks is confirmed by
# the FILL_REPRO check below (b4_fine_s0 dark sky 1-1 == its recorded plain 1-1 episodes, episode-identical)
PINNED = {
    J3 / "agent-step1" / "checkpoint_final.pt": "88c42ca9effac8bf3c068ae661502ca28abd63caf2cdc352c100b515e23dd284",
    J3 / "base" / "checkpoint_final.pt": "859854a1aa06192bfb37476c08bcd7283dfb8b082ab34378eac088e6406700e4",
    C1 / "attempt1-a2" / "final-agent" / "checkpoint_final.pt": "d5fad0403265182691e4f7f739d4f07d86a454ac7ae820715e19315c955a61a3",
    C1 / "attempt2-a3" / "final-agent" / "checkpoint_final.pt": "d0eb0e6d66e20ced101684c19e185c4422f900b993c3f86c4fd315ff07099401",
    C1 / "attempt3-a4" / "final-agent" / "checkpoint_final.pt": "5fadb9bed653e5f3cf0d5cebea96deb00d4cc428a5822de8024bef6ce50c1a25",
    CF / "attempt1-a5" / "final-agent" / "checkpoint_final.pt": "17bfa42300b0001d552b47a02b3db481e7b2067634cbc027dfb999ab2fd36620",
    CF / "attempt2-a6" / "final-agent" / "checkpoint_final.pt": "bd8190ab4840972cb00c8aafdd6b1407399041504d4896c8edbd5eb660738505",
    CF / "attempt3-a7" / "final-agent" / "checkpoint_final.pt": "d3ae7be2c3fa7f4852b4fd00018d6f396af5d1273c6e49d0cdde627762a3249c",
    C3 / "c3_agent_s100" / "checkpoint_final.pt": "17a96e56c2b0a7ec5aaa0eb359596137da5a9531675575fd7cc9a2215e5ffc89",
    C3 / "c3_agent_s101" / "checkpoint_final.pt": "8230d44c0b23e96e08d2503640a83046626a00d298478d59e80c7eb813a66313",
    C3 / "c3_agent_s102" / "checkpoint_final.pt": "b7660ad6cd7537fb8c1f7fba757350c83159a8411c58ec844f7963c1257d198d",
    C3 / "c3_base_s100" / "checkpoint_final.pt": "76779db0074ecc88f80fec228e3debb6d51b936681393ebf65d86c808bb01e8b",
    C3 / "c3_base_s101" / "checkpoint_final.pt": "b45a1b274c7cf33e521bc05b36eff74e1c092365dfd98431241b700872dece68",
    C3 / "c3_base_s102" / "checkpoint_final.pt": "4d00337a869d169b2c029ed34aaf20a7c18fc4e4b17fb0ca4aaa84bab313e414",
    C3 / "c3_random_s100" / "checkpoint_final.pt": "593baee5c1a2a5a605cf736484a3ace419779eae9c0eceebb3994128ef001f27",
    C3 / "c3_random_s101" / "checkpoint_final.pt": "666981648d457c4321487c1f13d8e5a706fc6aebfa5733cb5f322467fe04e7eb",
    C3 / "c3_random_s102" / "checkpoint_final.pt": "c72c56d22ec33a8575f916bd38e411604a834ef90de888bfac562c027ed07657",
    CZ_FILES["wsp_zero"] / "checkpoint_final.pt": "a3b9f72a21b9385ef0e01b3ca4683db233e61ad26cbc2059eb0d001a572b2174",
    CZ_FILES["wsp_zero_z2"] / "checkpoint_final.pt": "04d3ffbf2b634c1486b55783a6e0b666c3ab3cce28e88c1c2e3287256aa11ab1",
    CZ_FILES["wsp_zero_z3"] / "checkpoint_final.pt": "5e30afd1dc26820cd5fa9f617fb0a59b56a64fc1738abd629a4cb0545337e24a",
    CZ_FILES["ref_hop"] / "checkpoint_final.pt": "3da8124512cd8955709cf322983f313830634117426c15be60f8360a1acf7ce8",
    CZ_FILES["ref_hazard"] / "checkpoint_final.pt": "0776323c888977a8b3c8804f40c7ce5c648a7a149c132b5b396b23e0a8c6bfe3",
    B4 / "b4_fine_s0" / "table_final.npz": "1cca19d5d0dcd4691523d51dfd767480ac3e48e07de422e6a7c8368ff7502922",
    B4 / "b4_fine_s1" / "table_final.npz": "937b50e672fc62aee60d8722e06c863bf45dfc399684e0f83a5911a492489a3e",
    B4 / "b4_fine_s2" / "table_final.npz": "dbdc6b2d28e2d6a2fba167edc304c7ddf4a8e2482b8c0ebf1d6492db98a6a14c",
}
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


def pinned_file(path: Path) -> dict:
    """A file whose sha256 is pinned in PINNED; a different file raises."""
    if not path.is_file():
        return {"path": None, "info": "not found"}
    got = sha256(path)
    if got != PINNED[path]:
        raise ValueError(f"{path}: sha256 {got} != pinned {PINNED[path]}")
    return {"path": path, "sha256": got, "info": "verified (pinned sha256)"}


def node_network(run: str) -> dict:
    path, info = find_network(NETWORKS, run)
    return {"path": path, "sha256": info, "info": "verified (SHA256SUMS.txt)"} if path else {"path": None, "info": info}


def b12_networks() -> list[dict]:
    """The finished J9 runs and separate-goals runs; a run counts as finished when its summary.json says so."""
    nets = []
    for d in [*sorted(B12.glob("*_s*")), *sorted(GOAL_RUNS.glob("ddqn-goals-*_s*"))]:
        kind = d.name.split("-")[0]
        if kind not in B12_FILES or not (d / "summary.json").is_file():
            continue
        if json.loads((d / "summary.json").read_text(encoding="utf-8")).get("status") != "finished":
            continue
        nets.append({"family": "goals" if d.parent == GOAL_RUNS else "b12", "group": d.name.rsplit("_s", 1)[0], "network": d.name, "kind": kind,
                     "actions": "complex12", **plain_file(d / B12_FILES[kind])})
    ai = [(a, "opus", "wsp-opus-b12", want) for a, want in B12_OPUS.items()] + [(a, "fable", g, want) for a, (g, want) in B12_FABLE.items()]
    ai += [(a, "opus-zero", "wsp-zero-opus-b12", want) for a, want in B12_OPUS_ZERO.items()]
    for a, folder, group, want in ai:                 # J9w, the AI sessions: each attempt's final network
        net = plain_file(B12_AI / folder / f"j9w-{a}_final-agent_checkpoint_final.pt")
        if net["path"] and net["sha256"] != want:
            raise ValueError(f"{net['path']}: sha256 {net['sha256']} != {want}")
        if net["path"]:
            nets.append({"family": "b12", "group": group, "network": f"wsp-{a}-b12", "kind": "ddqn",
                         "actions": "complex12", **net, "info": "verified (pinned sha256)"})
    rules = plain_file(B12_RULES)
    if rules["path"]:
        if rules["sha256"] != B12_RULES_SHA:
            raise ValueError(f"{B12_RULES}: sha256 {rules['sha256']} != {B12_RULES_SHA}")
        nets.append({"family": "b12", "group": "rules-grid-b12", "network": "rules-grid-b12", "kind": "ddqn", "actions": "complex12",
                     **rules, "info": "verified (pinned sha256)"})
    if B12_HYBRID_GRID.is_file():
        chosen = json.loads(B12_HYBRID_GRID.read_text(encoding="utf-8"))
        for s in range(3):
            ppo, ppo_sha = find_network(B12_PAIRS_GRID, f"j9/ppo-grid-nr-b12_s{s}")
            ddqn, ddqn_sha = find_network(B12_PAIRS_GRID, f"j9/ddqn-grid-n3duel-b12_s{s}")
            if ppo and ddqn:
                nets.append({"family": "b12", "group": "hybrid-grid-b12", "network": f"hybrid-grid-b12_s{s}", "kind": "hybrid",
                             "actions": "complex12", "path": ppo, "ddqn": ddqn, "scale": chosen["scales"][f"b12s{s}"],
                             "beta": chosen["beta"], "sha256": f"{ppo_sha}+{ddqn_sha}", "info": "verified (SHA256SUMS.txt)"})
    if B12_HYBRID.is_file():      # the DDQN + PPO pairs, with the beta and scales eval_hybrid.py chose on seed 2000
        chosen = json.loads(B12_HYBRID.read_text(encoding="utf-8"))
        for s in range(3):
            ppo, ppo_sha = find_network(B12_PAIRS, f"j9/ppo-nr-b12_s{s}")
            ddqn, ddqn_sha = find_network(B12_PAIRS, f"j9/ddqn-n3duel-b12_s{s}")
            if ppo and ddqn:
                nets.append({"family": "b12", "group": "hybrid-b12", "network": f"hybrid-b12_s{s}", "kind": "hybrid",
                             "actions": "complex12", "path": ppo, "ddqn": ddqn, "scale": chosen["scales"][f"b12s{s}"],
                             "beta": chosen["beta"], "sha256": f"{ppo_sha}+{ddqn_sha}", "info": "verified (SHA256SUMS.txt)"})
    return nets


def button_networks() -> list[dict]:
    """Finished agents with 2 or 7 buttons that were never scored on the 7 test levels (H, for the tables per button set)."""
    groups = {"ddqn_base": ("2026-11-21_stage2-ddqn-1M/stage2_ddqn_s", "ddqn", "right2"),
              "ddqn_n3duel": ("2026-11-30_groups-1-3/ddqn_nstep3_dueling_s", "ddqn", "right2"),
              "ppo_nr": ("2026-11-26_stage6-and-ppo-tuning/s6_ppo_nr_s", "ppo", "right2"),
              "ppo_one22": ("2026-12-09_j8-many-levels/ppo-one22_s", "ppo", "simple7")}
    return [{"family": "buttons", "group": g, "network": f"{g}_s{s}", "kind": kind, "actions": acts, **node_network(f"{run}{s}")}
            for g, (run, kind, acts) in groups.items() for s in range(3)]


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
    # --- F (fill): networks only this family uses; the others are reused from the families above ---------------
    for s in range(3):   # Alon's PPO on 6 levels (1-1, 2-1, 3-1, 4-1, 4-2, 4-3): 4-2 is also a test level
        nets.append({"family": "fill", "group": "ppo_6levels", "network": f"ppo_ml6_s{s}", "kind": "ppo",
                     "actions": "right2", **node_network(f"2026-11-30_follow-ups/g3_ppo_ml6_nr_s{s}")})
    for s in range(3):   # Alon's J2 map DDQN (object grid, n-step 3, dueling): MISSING until it is on the Drive
        nets.append({"family": "fill", "group": "map_ddqn", "network": f"map_ddqn_s{s}", "kind": "ddqn",
                     "actions": "right2", **node_network(f"2026-12-09_j2-object-grid/grid_ddqn_n3duel_s{s}")})
    nets.append({"family": "fill", "group": "wsp_repair", "network": "wsp_j3_step1", "kind": "ddqn",
                 "actions": "right2", **pinned_file(J3 / "agent-step1" / "checkpoint_final.pt")})
    nets.append({"family": "fill", "group": "wsp_base", "network": "wsp_j3_base", "kind": "ddqn",
                 "actions": "right2", **pinned_file(J3 / "base" / "checkpoint_final.pt")})
    for i, t in enumerate(C1_ATTEMPTS, 1):   # the edit with the best practice score (seed 3000) of each attempt
        nets.append({"family": "fill", "group": "wsp_c1", "network": f"wsp_c1_a{i}", "kind": "ddqn",
                     "actions": "right2", **pinned_file(C1 / t / "final-agent" / "checkpoint_final.pt")})
    for i, t in zip((5, 6, 7), CF_ATTEMPTS):   # Fable round: the edit each agent named as its last step
        nets.append({"family": "fill", "group": "wsp_fable", "network": f"wsp_fable_a{i}", "kind": "ddqn",
                     "actions": "right2", **pinned_file(CF / t / "final-agent" / "checkpoint_final.pt")})
    for r in C3_RUNS:
        nets.append({"family": "fill", "group": f"wsp_c3_{r.split('_')[1]}", "network": f"wsp_{r}", "kind": "ddqn",
                     "actions": "right2", **pinned_file(C3 / r / "checkpoint_final.pt")})
    for name, folder in CZ_FILES.items():   # weights written by hand, no training (object grid, reads RAM)
        nets.append({"family": "fill", "group": "wsp_zero" if name.startswith("wsp_zero") else name, "network": name, "kind": "ddqn", "actions": "right2",
                     **pinned_file(folder / "checkpoint_final.pt")})
    for s in range(3):   # B4 box solver, fine cells (falls back to medium, coarse, then right+A)
        nets.append({"family": "fill", "group": "b4_fine", "network": f"b4_fine_s{s}", "kind": "cells",
                     "actions": "right2", **pinned_file(B4 / f"b4_fine_s{s}" / "table_final.npz")})
    return nets + b12_networks() + button_networks()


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
# F (fill): the same kind of checks for the new jobs' code paths (jobs planned under family "fill")
MT8 = PROJECT / "runs" / "stage-8-levels" / "master-table"
J3_STEP3 = COMMS / "2026-12-09_j3-weight-editing" / "step3"
J2_STAGE4 = COMMS / "2026-12-09_j2-object-grid" / "stage4" / "j2e_grid_ddqn_n3duel"
FILL_REPRO = [
    {"network": "viet_1_1", "mode": "deterministic", "condition": "plain", "level": "1-2", "nominal": 386.87,
     "ref": PUBLIC / "experiments/stage-8-levels/2026-12-08_researchers/episodes_same_noise.csv",
     "where": {"kind": "viet", "model": "1_1", "level": "1-2", "cond": "ours"}},
    # eval_generalization.py (the tool of the 1-1 cells of the 22-level rows) == this path
    {"network": "ppo-many22_s0", "mode": "deterministic", "condition": "plain", "level": "1-1", "nominal": 2109.43,
     "ref": MT8 / "11_many22_s0/eval_levels.csv", "where": {"policy_mode": "deterministic", "level": "1-1"}},
    {"network": "ppo-color22_s0", "mode": "deterministic", "condition": "plain", "level": "1-1", "nominal": 2699.73,
     "ref": MT8 / "11_color22_s0/eval_levels.csv", "where": {"policy_mode": "deterministic", "level": "1-1"}},
    {"network": "wsp_j3_step1", "mode": "greedy", "condition": "plain", "level": "1-1", "nominal": 1284.6,
     "ref": J3_STEP3 / "final-agent/episodes.csv", "where": {}},
    {"network": "wsp_j3_base", "mode": "greedy", "condition": "plain", "level": "1-1", "nominal": 1104.47,
     "ref": J3_STEP3 / "final-base/episodes.csv", "where": {}},
    *({"network": f"wsp_c1_a{i}", "mode": "greedy", "condition": "plain", "level": "1-1", "nominal": nom,
       "ref": COMMS / "2026-12-11_j3-c1-opus" / t / "step3" / "final-agent" / "episodes.csv", "where": {}}
      for i, t, nom in ((1, C1_ATTEMPTS[0], 1235.6), (2, C1_ATTEMPTS[1], 1306.4), (3, C1_ATTEMPTS[2], 1287.6))),
    *({"network": f"wsp_fable_a{i}", "mode": "greedy", "condition": "plain", "level": "1-1", "nominal": nom,
       "ref": COMMS / "2026-12-12_j3-c1-fable" / t / "step3" / "final-agent" / "episodes.csv", "where": {}}
      for i, t, nom in ((5, CF_ATTEMPTS[0], 1533.2), (6, CF_ATTEMPTS[1], 1312.3), (7, CF_ATTEMPTS[2], 1454.1))),
    *({"network": f"wsp_{r}", "mode": "greedy", "condition": "plain", "level": "1-1", "nominal": None,
       "ref": COMMS / "2026-12-11_j3-c3" / "scores" / r.replace("c3_", "c3e_") / "eval_levels.csv", "where": {}}
      for r in C3_RUNS),
    {"network": "wsp_zero", "mode": "greedy", "condition": "plain", "level": "1-1", "nominal": 2908.3,
     "ref": COMMS / "2026-12-14_j3z-write-from-zero/attempt-z1/step3/final-agent/episodes.csv", "where": {}},
    *({"network": f"wsp_zero_{z}", "mode": "greedy", "condition": "plain", "level": "1-1", "nominal": nom,
       "ref": COMMS / f"2026-12-14_j3z-write-from-zero/attempt-{z}/step3/final-agent/episodes.csv", "where": {}}
      for z, nom in (("z2", 2470.4), ("z3", 2915.5))),
    *({"network": f"ref_{k}", "mode": "greedy", "condition": "plain", "level": "1-1", "nominal": nom,
       "ref": PUBLIC / f"experiments/stage-7-innovation/2026-12-13_write-from-zero/references/{k}.csv", "where": {}}
      for k, nom in (("hop", 1038.4), ("hazard", 1891.1))),
    # the box solver reads RAM: dark sky 1-1 must equal its recorded plain 1-1 episodes
    {"network": "b4_fine_s0", "mode": "greedy", "condition": "dark_sky", "level": "1-1", "nominal": 2595,
     "ref": EXP7 / "2026-12-08_b4-exact-solver/episodes.csv", "where": {"run": "b4_fine_s0"}},
    # J9-01 scored with eval_generalization.py on 2026-12-15 == this path
    {"network": "ppo-grid22-b12_s0", "mode": "deterministic", "condition": "plain", "level": "1-1", "nominal": 2464,
     "ref": PROJECT / "runs/j9-scores/ppo-grid22-b12_s0/eval_levels.csv",
     "where": {"policy_mode": "deterministic", "level": "1-1"}},
    # Alon's J2 stage-4 eval (greedy, same protocol, run on cuda) == this CPU path; skipped while the networks are
    # missing (plan_jobs) or the reference file is missing (repro_report)
    *({"network": f"map_ddqn_s{s}", "mode": "greedy", "condition": "plain", "level": "1-1", "nominal": nom,
       "ref": J2_STAGE4 / "eval_levels.csv",
       "where": {"label": f"grid_ddqn_n3duel_s{s}", "policy_mode": "greedy", "level": "1-1"}}
      for s, nom in ((0, 2416.97), (1, 2107.6), (2, 2267.9))),
]


def fill_specs(nets: list[dict]) -> list[tuple]:
    """(net, mode, condition, level, cell) for family F. Only networks whose files are present are passed in."""
    modes = {"ppo": ["deterministic", "sampled"], "hybrid": ["greedy"], "ddqn": ["greedy"], "cells": ["greedy"],
             "viet": ["deterministic"]}
    specs = []
    for n in nets:
        fam, grp, ms = n["family"], n["group"], modes.get(n["kind"], [])
        if grp == "viet_1_1":
            specs += [(n, "deterministic", "plain", lv, "F") for lv in ("1-2", "1-3")]
        elif fam == "levels22":                       # 1-2 and 1-3 are training levels of these networks
            specs += [(n, m, "plain", lv, "F") for m in ms for lv in ("1-2", "1-3")]
        elif fam in ("b2_next", "hybrid") or grp in ("ppo_6levels", "map_ddqn"):
            specs += [(n, m, "plain", lv, "F") for m in ms for lv in TEST_LEVELS]
            if grp == "map_ddqn":                     # reads RAM: dark sky should change nothing (checked here)
                specs += [(n, "greedy", c, "1-1", "F") for c in ("plain", "dark_sky")]
        elif grp in ("wsp_repair", "wsp_base"):
            specs += [(n, "greedy", c, lv, "F") for c in ("plain", "dark_sky") for lv in ("1-1", "1-2", "1-3")
                      + TEST_LEVELS]
        elif grp in ("wsp_c1", "wsp_fable", *CZ_FILES) or grp.startswith("wsp_c3"):
            specs += [(n, "greedy", "dark_sky", "1-1", "F")]
            specs += [(n, "greedy", "plain", lv, "F") for lv in ("1-1", "1-2", "1-3") + TEST_LEVELS]
        elif grp == "b4_fine":
            specs += [(n, "greedy", "dark_sky", "1-1", "F")]
            specs += [(n, "greedy", "plain", lv, "F") for lv in ("1-2", "1-3") + TEST_LEVELS]
    return specs


def plan_jobs(nets: list[dict], out: Path, episodes: int) -> list[dict]:
    by_name = {n["network"]: n for n in nets}
    specs = []                              # (net, mode, condition, level, cell)
    for n in nets:
        if n["family"] in ("repro", "fill", "b12", "buttons", "goals"):
            continue
        modes = {"ppo": ["deterministic", "sampled"], "hybrid": ["greedy"], "viet": ["deterministic"], "viet7": ["deterministic"]}[n["kind"]]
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
    # F: every spec is tagged family "fill" (also for networks of the families above); added after the old specs,
    # so no existing job changes its cell, family or CSV name
    specs = [(*s, None) for s in specs]
    specs += [(*s, "fill") for s in fill_specs(nets)]
    specs += [(by_name[r["network"]], r["mode"], r["condition"], r["level"], "F", "fill") for r in FILL_REPRO
              if r["network"] in by_name and by_name[r["network"]]["family"] != "b12"]
    for n in nets:
        if n["family"] in ("b12", "buttons", "goals"):
            cell = {"b12": "G", "buttons": "H", "goals": "J"}[n["family"]]
            m = "deterministic" if n["kind"] == "ppo" else "greedy"
            specs += [(n, m, "plain", lv, cell, n["family"]) for lv in ("1-1", "1-2", "1-3") + TEST_LEVELS]
            specs.append((n, m, "dark_sky", "1-1", cell, n["family"]))
        if n["family"] == "b12" and n["kind"] != "cells" and "-grid" not in n["network"]:   # only agents that see the picture
            specs += [(n, m, c, "1-1", "I", "colors") for c in MORE_COLORS]
    jobs, seen = [], set()
    for n, mode, cond, level, cell, fam in specs:
        key = (n["network"], mode, cond, level)
        if key in seen:
            continue
        seen.add(key)
        jobs.append({"cell": cell, "family": fam or ("repro" if cell == "check" else n["family"]), "group": n["group"],
                     "network": n["network"], "kind": n["kind"], "actions": n["actions"], "mode": mode,
                     "condition": cond, "level": level, "sha256": n.get("sha256", ""), "path": n["path"],
                     "ddqn": n.get("ddqn"), "scale": n.get("scale"), "beta": n.get("beta", BETA), "episodes": episodes,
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

        if job["kind"] == "cells":       # B4 box solver: reads env.unwrapped.ram, ignores the observation
            from cell_solver.cells import FALLBACK, keys_for
            from cell_solver.train import CellPolicy, load_tables

            sizes = FALLBACK["fine"]

            class Counting(CellPolicy):  # same decisions as CellPolicy.__call__; counts the table layer used
                def __init__(s, *a):
                    super().__init__(*a)
                    s.layer, s.marks = [0] * (len(sizes) + 1), []

                def __call__(s, obs=None):
                    s.calls += 1
                    for i, (key, t) in enumerate(zip(keys_for(s.env.unwrapped.ram, s.sizes), s.tables)):
                        a, _ = t.greedy(t.index.get(key))
                        if a is not None:
                            s.layer[i] += 1
                            return a
                    s.layer[-1] += 1
                    return action_set.default_action()

                def on_episode_start(s):
                    s.marks.append(list(s.layer))

            pol = Counting(sizes, load_tables(Path(job["path"]), sizes))

            def mk():
                pol.env = recolored_env(cond, level, "pixels")
                return pol.env

            res = evaluate(pol, make_env_fn=mk, on_episode_start=pol.on_episode_start, **kw)
            ends = pol.marks[1:] + [list(pol.layer)]
            extra = []
            for a, b in zip(pol.marks, ends):
                d = [y - x for x, y in zip(a, b)]
                tot = max(sum(d), 1)
                extra.append({f"layer_{nm}": round(v / tot, 4) for nm, v in zip(list(sizes) + ["right_a"], d)})
            common = {k: job[k] for k in ("cell", "group", "network", "mode", "condition", "level", "actions",
                                          "sha256")}
            return [{**common, **r, **extra[i]} for i, r in enumerate(res["rows"])]
        if job["kind"] == "hybrid":
            from innovation_eval.hybrid import HybridPolicy

            pol = HybridPolicy(job["path"], job["ddqn"], job["beta"], job["scale"])
            obs_type, extra = pol.obs_type, pol.stats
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
    for r in REPRO + FILL_REPRO:
        j = by_key.get((r["network"], r["mode"], r["condition"], r["level"]))
        if j is None or not Path(j["csv"]).is_file():
            continue
        got = [int(x["max_x"]) for x in read_csv(j["csv"])]
        ref_path = Path(j["csv"]).parent / r["ref"][4:] if str(r["ref"]).startswith("job:") else Path(r["ref"])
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
    rows += fill_test7(jobs)
    if rows:
        write_rows(out / "summary.csv", rows)
        print(f"summary: {len(rows)} rows -> {out / 'summary.csv'}")


def random_ref() -> dict[str, dict[str, float]]:
    """{actions: {level: random max_x mean}} from runs/stage-8-levels/random-ref/<actions>/metrics.csv."""
    ref = {}
    for acts in ACTION_SETS:
        path = RANDOM_REF / acts / "metrics.csv"
        if path.is_file():
            ref[acts] = {r["level"]: float(r["max_x_mean"]) for r in read_csv(path) if r["policy_mode"] == "random"}
    return ref


def fill_test7(jobs: list[dict]) -> list[dict]:
    """F rows on the test levels: per network mean over the levels of (agent mean max_x / random mean max_x with
    the network's buttons); the row is the mean over networks. Written only when every planned job is done.
    Variants: all 7, without 6-4 (as analyze_test7.py), and for ppo_6levels without 4-2 (a training level)."""
    ref, rows = random_ref(), []
    groups: dict[tuple, list[dict]] = {}
    for j in jobs:
        if j["cell"] in ("F", "G", "H", "J") and j["level"] in TEST_LEVELS:
            groups.setdefault((j["cell"], j["group"], j["mode"], j["condition"], j["actions"]), []).append(j)
    for (cell, group, mode, cond, acts), js in sorted(groups.items()):
        if cell in ("G", "H", "J"):      # runs arrive one by one: use the networks whose 7 levels are done
            js = [j for j in js if all(Path(k["csv"]).is_file() for k in js if k["network"] == j["network"])]
        if not js or not all(Path(j["csv"]).is_file() for j in js) or acts not in ref:
            continue
        per: dict[str, dict[str, float]] = {}
        for j in js:
            per.setdefault(j["network"], {})[j["level"]] = mean([int(x["max_x"]) for x in read_csv(j["csv"])])
        if any(set(v) != set(TEST_LEVELS) for v in per.values()):
            continue
        variants = {"test7_ratio": TEST_LEVELS, "test7_ratio_no6-4": tuple(l for l in TEST_LEVELS if l != "6-4")}
        if group == "ppo_6levels":
            variants["test7_ratio_no4-2"] = tuple(l for l in TEST_LEVELS if l != "4-2")
        for name, lvs in variants.items():
            sc = {n: mean([v[l] / ref[acts][l] for l in lvs]) for n, v in per.items()}
            ms = list(sc.values())
            rows.append({"cell": cell, "group": group, "mode": mode, "level": name, "condition": cond,
                         "mean": round(mean(ms), 3),
                         "sd_over_networks": round(statistics.stdev(ms), 3) if len(ms) > 1 else "",
                         "n_networks": len(ms), "n_networks_planned": len(per),
                         "episodes_per_network": f"{len(lvs)} levels x random {acts}",
                         "per_network": ";".join(f"{n}={v:.3f}" for n, v in sorted(sc.items()))})
        if cell in ("G", "H", "J"):
            sc = {n: mean([v[l] for l in TEST_LEVELS]) for n, v in per.items()}
            ms = list(sc.values())
            rows.append({"cell": cell, "group": group, "mode": mode, "level": "test7_distance", "condition": cond,
                         "mean": round(mean(ms), 1),
                         "sd_over_networks": round(statistics.stdev(ms), 1) if len(ms) > 1 else "",
                         "n_networks": len(ms), "n_networks_planned": len(per),
                         "episodes_per_network": f"{len(TEST_LEVELS)} levels, mean max_x",
                         "per_network": ";".join(f"{n}={v:.1f}" for n, v in sorted(sc.items()))})
    return rows


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--episodes", type=int, default=EPISODES, help="only for tests, with another --out")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--only", default="", help=f"comma list of families {FAMILIES} or groups")
    p.add_argument("--list", action="store_true", help="only show the networks (found / missing, sha256)")
    p.add_argument("--plan", action="store_true", help="only show the job plan (done / to run per family); runs nothing")
    p.add_argument("--report-to", type=Path, default=None,
                   help="run no jobs; write repro.csv + summary.csv from the finished job CSVs into this folder")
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
    plan = plan_jobs([n for n in nets if n["path"] is not None], a.out, a.episodes)
    jobs = [j for j in plan if not only or j["family"] in only or j["group"] in only or j["network"] in only]
    if a.plan or a.report_to:
        fams: dict[str, list[int]] = {}
        for j in jobs:
            fams.setdefault(j["family"], [0, 0])[0 if is_done(Path(j["csv"]), a.episodes) else 1] += 1
        for fam, (done, todo) in sorted(fams.items()):
            print(f"plan {fam:9} {done + todo:4} jobs: {done:4} done, {todo:4} to run")
        print(f"plan total {len(jobs)} jobs: {sum(v[0] for v in fams.values())} done, "
              f"{sum(v[1] for v in fams.values())} to run")
        if a.report_to:
            a.report_to.mkdir(parents=True, exist_ok=True)
            rep = repro_report(plan, a.report_to)
            summary(plan, a.report_to)
            return int(any(not r["episodes_identical"] for r in rep))
        return 0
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
    # repro.csv / summary.csv always cover the full plan (with --only they used to be overwritten by the subset)
    rep = repro_report(plan, a.out)
    summary(plan, a.out)
    bad = [r for r in rep if not r["episodes_identical"]]
    print(f"finished: {failed} failed, {len(bad)} repro mismatches, {len(missing)} networks missing")
    return int(failed > 0 or bool(bad))


if __name__ == "__main__":
    sys.exit(main())
