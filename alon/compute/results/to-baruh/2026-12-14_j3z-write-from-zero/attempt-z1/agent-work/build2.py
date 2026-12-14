"""Network 2. See why2.md. Every number is a design choice explained there; nothing is fitted or searched."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from netlib import ENEMY, MARIO, SOLID, Net

NEW, PREV, PREV2 = 3, 2, 1  # frame 3 = newest map


def pass_rows(n, name):
    """2 conv2 filters: conv1 feature summed over column pairs, rows kept (row = 2r + a)."""
    base = n.n2
    n.n2 += 2
    assert n.n2 <= 64
    for a in (0, 1):
        n.w["3.weight"][base + a, n.f1[name], 1 + a, 1:3] = 1.0
    n.rows = getattr(n, "rows", {})
    n.rows[name] = base
    return base


def row_terms(n, name, weight):
    """Terms whose sum is weight * (row of the feature), for a feature that is 1 in exactly one cell."""
    out = []
    if name in n.full:
        for y in range(13):
            for x in range(16):
                out.append((n.at(name, y, x), weight * y))
    else:
        base = n.rows[name]
        for a in (0, 1):
            for r in range(7):
                if 2 * r + a > 12:
                    continue
                for c in range(8):
                    out.append(((base + a) * 56 + r * 8 + c, weight * (2 * r + a)))
    return out


def build(path, opts=None):
    o = dict(air_zone=(2, 3, 4), ledge_zone=(0, 1, 2, 3), ceiling=True)
    o.update(opts or {})
    n = Net()
    # ---------------- conv1: local features ----------------
    feet = lambda f: [(f, MARIO, 0, 0, 1), (f, MARIO, 1, 0, -1)]  # Mario cell with no Mario cell under it
    n.conv1("feet", feet(NEW))
    n.conv1("solid", [(NEW, SOLID, 0, 0, 1)])
    n.conv1("enemy", [(NEW, ENEMY, 0, 0, 1)])
    n.conv1("feet_prev", feet(PREV))
    n.conv1("solid_prev", [(PREV, SOLID, 0, 0, 1)])
    n.conv1("feet_prev2", feet(PREV2))
    # AIR: nothing solid directly under the feet cell.  AIRV ("clearly in the air"): also nothing solid down-left,
    # so standing on an edge with the centre already past it does not count.
    for name, f in (("air", NEW), ("air_prev", PREV)):
        n.conv1(name, feet(f) + [(f, SOLID, 1, 0, -1)])
    for name, f in (("airv", NEW), ("airv_prev", PREV)):
        n.conv1(name, feet(f) + [(f, SOLID, 1, 0, -1), (f, SOLID, 1, -1, -1)])
    n.conv1("wadj", feet(NEW) + [(NEW, SOLID, 0, 1, 1)], bias=-1)
    n.conv1("wdiag", feet(NEW) + [(NEW, SOLID, 1, 0, -1), (NEW, SOLID, 1, 1, 1)], bias=-1)
    # ---------------- conv2 ----------------
    for name in ("feet", "solid", "enemy", "feet_prev", "solid_prev"):
        n.pass_full(name)
    for name in ("air", "air_prev", "airv", "airv_prev", "wadj", "wdiag"):
        n.pass_pool(name)
    pass_rows(n, "feet_prev2")
    cnt = lambda name, wt: [(i, wt) for i in n.count(name)]
    col = lambda name, m, wt: [(n.at(name, y, m), wt) for y in range(13)]
    # ---------------- Linear 6: rules ----------------
    BIG = -100
    n.unit("wadj", cnt("wadj", 1), 0, out=1)
    n.unit("wdiag", cnt("wdiag", 1), 0, out=1)
    # V1: clearly in the air and one row lower than a decision ago -> no A (A is released during every fall)
    n.unit("falling", row_terms(n, "feet", 1) + row_terms(n, "feet_prev", -1) + cnt("airv", 13), -13, out=BIG)
    # L1, L2: just came down (in the air a decision ago, not now) and the fall was NOT seen a decision ago
    # (so A may still be down): one decision without A.
    n.unit("landed1", cnt("air_prev", 10) + cnt("air", -10) + row_terms(n, "feet_prev", -1)
           + row_terms(n, "feet_prev2", 1), -9, out=BIG)
    n.unit("landed2", cnt("air_prev", 1) + cnt("air", -1) + cnt("airv_prev", -1), 0, out=BIG)
    # PG(m, m2): the ground row (11) is missing in the column right of Mario, now (column m) and also a decision
    # ago (column m2): the second look at the edge = 3-9 px before it.
    for m in range(16):
        for m2 in (m - 1, m, m + 1):
            if not 0 <= m2 < 16:
                continue
            terms = col("feet", m, 1) + [(n.at("solid", 11, m + 1), -1)]
            terms += col("feet_prev", m2, 1) + [(n.at("solid_prev", 11, m2 + 1), -1)]
            n.unit(f"pg{m}_{m2}", terms, -1 - (m + 1 > 15) - (m2 + 1 > 15), out=1)
    # PA(m): no solid under Mario's cell and the ground row is missing under him or 1-2 columns ahead: hold A
    # (also the last chance to jump when his centre is already past the edge)
    for m in range(16):
        terms = col("feet", m, 3) + cnt("air", 3) + [(n.at("solid", 11, m + d), -1) for d in (0, 1, 2)]
        n.unit(f"pa{m}", terms, -3 - sum(m + d > 15 for d in (0, 1, 2)), out=1)
    # EN_G(y, m): on the ground at (y, m). Enemy on his row 1-2 columns ahead, or 3 columns ahead when there are
    # no bricks 3 rows up over the next 3 columns (under bricks a jump is short: start it later); or an enemy
    # lower than him 0-3 columns ahead (he is on a pipe).
    K = 20
    for y in range(13):
        for m in range(16):
            terms = [(n.at("feet", y, m), K)] + cnt("air", -K)
            terms += [(n.at("enemy", y, m + 1), 4), (n.at("enemy", y, m + 2), 4), (n.at("enemy", y, m + 3), 1)]
            if o["ceiling"]:
                terms += [(n.at("solid", y - 3, m + d), -1) for d in (0, 1, 2)]
            for r in range(y + 1, 13):
                terms += [(n.at("enemy", r, m + d), 4) for d in o["ledge_zone"]]
            n.unit(f"eng{y}_{m}", terms, -K, out=1)
    # EN_A(y, m): in the air at (y, m): keep A down while an enemy at his row or lower is 2-4 columns ahead
    # (letting go now would bring him down just in front of it); with enemies only nearer, let go.
    for y in range(13):
        for m in range(16):
            terms = [(n.at("feet", y, m), K)] + cnt("air", K)
            for r in range(y, 13):
                terms += [(n.at("enemy", r, m + d), 1) for d in o["air_zone"]]
            n.unit(f"ena{y}_{m}", terms, -2 * K, out=1)
    n.save(path, q1_bias=-0.5)
    return n


if __name__ == "__main__":
    build(sys.argv[1] if len(sys.argv) > 1 else "work/try2.npz")
