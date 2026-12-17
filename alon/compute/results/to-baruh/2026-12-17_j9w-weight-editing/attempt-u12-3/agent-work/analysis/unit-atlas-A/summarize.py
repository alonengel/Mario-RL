"""Print a readable per-unit summary of atlas_data.json. python summarize.py [unit ...]"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
NAMES = ["noop", "R", "R+A", "R+B", "R+A+B", "A", "L", "L+A", "L+B", "L+A+B", "down", "up"]
D = json.loads((HERE / "atlas_data.json").read_text())
bins = D["bins"]
units = [int(a) for a in sys.argv[1:]] or D["units"]


def topcells(m, k=3, sign=None):
    m = np.array(m)
    if sign == "abs":
        idx = np.argsort(-np.abs(m).ravel())[:k]
    elif sign == "neg":
        idx = np.argsort(m.ravel())[:k]
    else:
        idx = np.argsort(-m.ravel())[:k]
    return " ".join(f"({i // 7},{i % 7}){m.ravel()[i]:+.2f}" for i in idx)


for u in units:
    d = D["data"][str(u)]
    print(f"===== unit {u}  b7 {d['b7']:+.3f}  pre mean {d['pre_mean']:.2f} sd {d['pre_std']:.2f}")
    print(f" firing all {d['f_all']:.3f} LOW {d['f_low']:.3f} HIGH {d['f_high']:.3f} MID {d['f_mid']:.3f}  n_active {d['n_active']} "
          f"in {d['episodes_active']} episodes")
    print(f" act|active mean {d['mean_act_active']:.2f} median {d['median_act_active']:.2f} max {d['max_act']:.2f} | "
          f"act|active LOW {d['mean_act_active_low']:.2f} HIGH {d['mean_act_active_high']:.2f} | mean(all) LOW {d['mean_low']:.2f} "
          f"HIGH {d['mean_high']:.2f} MID {d['mean_mid']:.2f}")
    print(f" mass from loop {d['mass_from_loop']:.2f}, from LOW {d['mass_from_low']:.2f}, from stall {d['mass_from_stall']:.2f} | "
          f"f_loop {d['f_loop']:.3f} f_nonloop {d['f_nonloop']:.3f} | mean loop {d['mean_loop']:.2f} nonloop {d['mean_nonloop']:.2f}")
    print(f" corr Qmax {d['corr_qmax']:+.2f} (nonloop {d['corr_qmax_nonloop']:+.2f}), corr x nonloop {d['corr_x_nonloop']:+.2f}; "
          f"x active p10/50/90 {d['x_active_p10_p50_p90']}; Qmax median when active {d['qmax_active_median']:.1f}")
    print(f" dx(prev->now) active {d['dx_active']:.2f} vs inactive {d['dx_inactive']:.2f}; curA {d['curA_active']:.2f}/{d['curA_inactive']:.2f}; "
          f"prevA {d['prevA_active']:.2f}/{d['prevA_inactive']:.2f}; holdA {d['holdA_active']:.2f}/{d['holdA_inactive']:.2f}")
    print(f" actions when active: {d['actions_when_active']}  top episodes by mass: {d['top_episodes_mass']}")
    xa = np.array(d["xbin_mean_all"], float)
    xn = np.array(d["xbin_mean_nonloop"], float)
    nn = np.array(d["xbin_n"])
    ok = np.isfinite(xa)
    o = np.argsort(-np.nan_to_num(xa, nan=-1))[:5]
    print(" xbins all (top5): " + " ".join(f"{bins[b]}-{bins[b + 1]}:{xa[b]:.1f}(n{nn[b]})" for b in o))
    o2 = np.argsort(-np.nan_to_num(xn, nan=-1))[:5]
    print(" xbins nonloop (top5): " + " ".join(f"{bins[b]}-{bins[b + 1]}:{xn[b]:.1f}(n{d['xbin_n_nonloop'][b]})" for b in o2))
    print(" xbin profile all: " + " ".join(f"{bins[b]}:{xa[b]:.1f}" for b in range(len(xa)) if ok[b]))
    print(" xbin profile nonloop: " + " ".join(f"{bins[b]}:{xn[b]:.1f}" for b in range(len(xn)) if np.isfinite(xn[b])))
    print(f" mass |w|*mf top: {topcells(d['mass_map'])} | net at those: " +
          " ".join(f"({i // 7},{i % 7}){np.array(d['net_map']).ravel()[i]:+.2f}" for i in np.argsort(-np.array(d['mass_map']).ravel())[:3]))
    print(f" net top+: {topcells(d['net_map'])} | net top-: {topcells(d['net_map'], sign='neg')} | net total {np.sum(d['net_map']):+.2f}")
    print(f" var-share top+: {topcells(d['var_share_map'])} | top-: {topcells(d['var_share_map'], sign='neg')}")
    print(f" disc ({d['disc_groups']}) top+: {topcells(d['disc_map'])} | top-: {topcells(d['disc_map'], sign='neg')} | sum {np.sum(d['disc_map']):+.2f}")
    print(f" active contrib top+: {topcells(d['active_contrib_map'])} | top-: {topcells(d['active_contrib_map'], sign='neg')}")
    col = np.array(d["w9_centered"])
    print(f" W9 centered: " + " ".join(f"{NAMES[k]}:{col[k]:+.2f}" for k in np.argsort(-col)) + f" | W9 mean {d['w9_mean']:+.3f}")
    print(f" fav {d['fav2']} {np.round(d['fav2_val'], 2)} dis {d['dis2']} {np.round(d['dis2_val'], 2)}; typical contrib fav "
          f"{np.round(d['typ_contrib_fav2'], 2)} dis {np.round(d['typ_contrib_dis2'], 2)}; value shift {d['typ_value_shift']:+.2f}")
    if "decisive_frac" in d:
        print(f" decisive {d['decisive_frac']:.3f} (n {d['decisive_n']}; HIGH {d['decisive_frac_high']:.3f} LOW {d['decisive_frac_low']:.3f}) "
              f"pairs (without->with): {d['decisive_pairs']}")
    print(f" montage top rows {d.get('montage_top_rows')} weak {d.get('montage_weak_rows')}")
