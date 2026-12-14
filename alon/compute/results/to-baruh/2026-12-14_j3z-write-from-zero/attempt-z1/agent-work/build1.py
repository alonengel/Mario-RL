"""Network 1: a hand-written reactive controller. See why1.md."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from netlib import ENEMY, MARIO, SOLID, Net

NEW, PREV = 3, 2  # frame 3 = newest map, frame 2 = one decision earlier


def build(path):
    n = Net()
    # ---------------- conv1: local features ----------------
    # FEET: Mario's lowest cell (a Mario cell with no Mario cell under it), so big Mario counts once
    n.conv1("feet", [(NEW, MARIO, 0, 0, 1), (NEW, MARIO, 1, 0, -1)])
    n.conv1("solid", [(NEW, SOLID, 0, 0, 1)])
    n.conv1("enemy", [(NEW, ENEMY, 0, 0, 1)])
    # AIR: Mario's feet cell with nothing solid directly under it (newest map / one decision earlier)
    n.conv1("air", [(NEW, MARIO, 0, 0, 1), (NEW, MARIO, 1, 0, -1), (NEW, SOLID, 1, 0, -1)])
    n.conv1("air_prev", [(PREV, MARIO, 0, 0, 1), (PREV, MARIO, 1, 0, -1), (PREV, SOLID, 1, 0, -1)])
    # WADJ: solid in the cell right of Mario's feet cell (a wall he walks into)
    n.conv1("wadj", [(NEW, MARIO, 0, 0, 1), (NEW, MARIO, 1, 0, -1), (NEW, SOLID, 0, 1, 1)], bias=-1)
    # WDIAG: in the air, and the cell down-right is solid (the top of the wall he is climbing past)
    n.conv1("wdiag", [(NEW, MARIO, 0, 0, 1), (NEW, MARIO, 1, 0, -1), (NEW, SOLID, 1, 0, -1), (NEW, SOLID, 1, 1, 1)],
            bias=-1)
    # ---------------- conv2: carry them to the Linear layer ----------------
    for name in ("feet", "solid", "enemy"):
        n.pass_full(name)
    for name in ("air", "air_prev", "wadj", "wdiag"):
        n.pass_pool(name)
    # ---------------- Linear 6: rules ----------------
    n.unit("wadj", [(i, 1) for i in n.count("wadj")], 0, out=1)
    n.unit("wdiag", [(i, 1) for i in n.count("wdiag")], 0, out=1)
    # LANDED: in the air one decision ago, not now -> one decision without A (so A is released after every landing)
    n.unit("landed", [(i, 1) for i in n.count("air_prev")] + [(i, -1) for i in n.count("air")], 0, out=-100)
    # PIT(m): Mario in column m and the ground row (11) is missing in column m or m + 1
    for m in range(16):
        terms = [(n.at("feet", y, m), 2) for y in range(13)]
        terms += [(n.at("solid", 11, m), -1), (n.at("solid", 11, m + 1), -1)]
        n.unit(f"pit{m}", terms, -1 if m == 15 else 0, out=1)  # column 16 is off the map: count it as ground
    # PIT2(m): Mario in column m, in the air, and the ground is missing 2 columns ahead: keep A down, so a jump
    # that started just before a pit (a random one) becomes a full jump and clears it
    for m in range(14):
        terms = [(n.at("feet", y, m), 1) for y in range(13)] + [(i, 1) for i in n.count("air")]
        terms += [(n.at("solid", 11, m + 2), -1)]
        n.unit(f"pit2_{m}", terms, -1, out=1)
    # ENEMY(y, m): Mario's feet at (y, m) and an enemy at his row in the 3 columns ahead,
    # or lower than him in his column or the 5 columns ahead (he is on a pipe or in the air and it is below)
    K = 20
    for y in range(13):
        for m in range(16):
            terms = [(n.at("feet", y, m), K)]
            for dx in (1, 2, 3):
                terms.append((n.at("enemy", y, m + dx), 1))
            for r in range(y + 1, 13):
                for dx in (0, 1, 2, 3, 4, 5):
                    terms.append((n.at("enemy", r, m + dx), 1))
            n.unit(f"en{y}_{m}", terms, -K, out=1)
    n.save(path, q1_bias=-0.5)
    return n


if __name__ == "__main__":
    build(sys.argv[1] if len(sys.argv) > 1 else "work/try1.npz")
