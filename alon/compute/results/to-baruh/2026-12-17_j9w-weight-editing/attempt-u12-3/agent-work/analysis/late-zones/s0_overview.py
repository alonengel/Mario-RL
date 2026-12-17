"""Overview of call 001: rows, exact hidden check, last decisions of the target games."""
import numpy as np

from lz_common import NAMES, SHORT, TARGETS, exact_hidden, load_trace, ep_rows, HAS_A

t, res = load_trace(1)
print("call 001 rows", len(t["episode"]), "keys", sorted(t.keys()))
rows, h, q = exact_hidden(1)
print("rebuilt rows", len(rows))
dq = np.abs(q - t["q"][rows]).max()
agree = (q.argmax(1) == t["q"][rows].argmax(1)).mean()
dh = np.abs(h - t["hidden"][rows].astype(np.float32)).max()
print(f"exact vs recorded: max|dq| {dq:.2e}, argmax agreement {agree:.4f}, max|dh| {dh:.3f}")
for zone, eps in TARGETS.items():
    for e in eps:
        r = ep_rows(t, e)
        er = res["episodes"][e]
        print(f"\n=== zone {zone} ep {e}: len {len(r)} max_x {er['max_x']} end {er['end']} start_steps {er['start_steps']}")
        out = []
        for p in range(max(0, len(r) - 24), len(r)):
            i = r[p]
            qq = t["q"][i]
            o = np.argsort(-qq)
            out.append(f"{p}:{t['x_before'][i]}:{SHORT[t['action'][i]]}{'*' if t['random'][i] else ''}:{qq.max():.1f}"
                       f"(2nd {SHORT[o[1]]} -{qq[o[0]] - qq[o[1]]:.2f})")
        for k in range(0, len(out), 6):
            print("   " + "  ".join(out[k:k + 6]))
