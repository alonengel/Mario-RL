"""Build the late-enemies proposals on top of the current network log/steps/02/network.npz.

E2 'jump at the goomba pair after pit 2': dead unit 246 := relu(f114 + f2517 + f2752 + f2778 - 12.5)
    (ch2 r2 c2, ch51 r2 c4, ch56 r1 c1, ch56 r4 c6: block/brick layout seen when Mario is at x ~1487-1523),
    9.weight[:,246] = 0 except R+A+B (row 4) = +6.0.
Files: work/agents2/late-enemies/E2_pair1500.npz (and further variants built below if requested)."""
import sys

import numpy as np

from common import CUR, ROOT, load_net

OUT = ROOT / "work" / "agents2" / "late-enemies"
sys.path.insert(0, str(ROOT / "work" / "scripts"))
from edit_util import save  # noqa: E402  (checks float32, shapes, protected arrays; reports size vs base)

E2_UNIT, E2_FEATS, E2_T, E2_K = 246, (114, 2517, 2752, 2778), 12.5, 6.0


def add_e2(w):
    u = E2_UNIT
    w["7.weight"][u, :] = 0.0
    for f in E2_FEATS:
        w["7.weight"][u, f] = np.float32(1.0)
    w["7.bias"][u] = np.float32(-E2_T)
    w["9.weight"][:, u] = 0.0
    w["9.weight"][4, u] = np.float32(E2_K)
    return w


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "E2"
    w = load_net(CUR)
    if which == "E2":
        w = add_e2(w)
        save(w, OUT / "E2_pair1500.npz")
