"""Network 4. See why4.md. Every number is a design choice explained there; nothing is fitted or searched."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from netlib import ENEMY, MARIO, SOLID, Net

NEW, PREV, PREV2, PREV3 = 3, 2, 1, 0  # frame 3 = newest map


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
    o = dict(air_zone=(2, 3, 4), ledge_zone=(0, 1, 2, 3), high_zone=(0, 1, 2, 3, 4, 5), ceiling=False,
             cols=range(2, 14), emergency=(1, 2))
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
    n.conv1("feet_prev3", feet(PREV3))
    # AIR: nothing solid directly under the feet cell.  AIRV ("clearly in the air"): also nothing solid down-left,
    # so standing on an edge with the centre already past it does not count.
    for name, f in (("air", NEW), ("air_prev", PREV)):
        n.conv1(name, feet(f) + [(f, SOLID, 1, 0, -1)])
    n.conv1("airv", feet(NEW) + [(NEW, SOLID, 1, 0, -1), (NEW, SOLID, 1, -1, -1)])
    n.conv1("air_prev2", feet(PREV2) + [(PREV2, SOLID, 1, 0, -1)])
    n.conv1("enemy_prev", [(PREV, ENEMY, 0, 0, 1)])
    n.conv1("wadj", feet(NEW) + [(NEW, SOLID, 0, 1, 1)], bias=-1)
    n.conv1("wdiag", feet(NEW) + [(NEW, SOLID, 1, 0, -1), (NEW, SOLID, 1, 1, 1)], bias=-1)
    # ---------------- conv2 ----------------
    for name in ("feet", "solid", "enemy", "feet_prev", "solid_prev", "enemy_prev"):
        n.pass_full(name)
    for name in ("air", "air_prev", "air_prev2", "airv", "wadj", "wdiag"):
        n.pass_pool(name)
    pass_rows(n, "feet_prev2")
    pass_rows(n, "feet_prev3")
    cnt = lambda name, wt: [(i, wt) for i in n.count(name)]
    col = lambda name, m, wt, y0=0: [(n.at(name, y, m), wt) for y in range(y0, 13)]
    # ---------------- Linear 6: rules ----------------
    BIG = -100
    n.unit("wadj", cnt("wadj", 1), 0, out=1)
    n.unit("wdiag", cnt("wdiag", 1), 0, out=1)
    # LANDED: no solid under him a decision ago, solid under him now -> one decision without A. At this look he may
    # still be a few px above the ground; pressing now would be "A pressed in the air" and block the next jump.
    n.unit("landed", cnt("air_prev", 1) + cnt("air", -1), 0, out=BIG)
    # NOTASC: clearly in the air and not rising -> no A. V = 4*row3 - 2*row2 - row1 - row0 is < 0 exactly when the
    # last change of his row within 3 decisions was upward. So A is only ever held while he rises.
    n.unit("notasc", row_terms(n, "feet", 4) + row_terms(n, "feet_prev", -2) + row_terms(n, "feet_prev2", -1)
           + row_terms(n, "feet_prev3", -1) + cnt("airv", 60), 1 - 60, out=BIG)
    # PG(m, m2): on the ground, and the ground row (11) is missing in the column right of Mario now (column m)
    # and also a decision ago (column m2): the second look at the edge = 3-9 px before it.
    for m in range(16):
        for m2 in (m - 1, m, m + 1):
            if not 0 <= m2 < 16:
                continue
            terms = col("feet", m, 1) + [(n.at("solid", 11, m + 1), -1)]
            terms += col("feet_prev", m2, 1) + [(n.at("solid_prev", 11, m2 + 1), -1)] + cnt("air", -3)
            n.unit(f"pg{m}_{m2}", terms, -1 - (m + 1 > 15) - (m2 + 1 > 15), out=1)
    # PA_over(m): no solid under his cell and no ground row in his column: he is over the hole (hold A), or
    # stands on the edge with his centre past it (last chance to jump).
    for m in range(16):
        n.unit(f"pao{m}", col("feet", m, 1) + cnt("air", 1) + [(n.at("solid", 11, m), -1)], -1, out=1)
    # PA_ahead(m): in the air at ground-level heights (rows 6-10) and the hole starts 1-2 columns ahead: hold A.
    # Not higher up: above the top of the stairs he must come down on the plateau before the hole, not fly on.
    for m in range(16):
        terms = col("feet", m, 2, 6) + cnt("air", 2) + [(n.at("solid", 11, m + d), -1) for d in (1, 2)]
        n.unit(f"paa{m}", terms, -2 - sum(m + d > 15 for d in (1, 2)), out=1)
    # EN_G(y, m): on the ground at (y, m). Enemy on his row 1-2 columns ahead, or 3 columns ahead when there are
    # no bricks 3 rows up over the next 3 columns (under bricks a jump is short: start it later); or an enemy
    # lower than him 0-3 columns ahead (he is on a pipe).
    K = 20
    for y in range(13):
        for m in o["cols"]:
            terms = [(n.at("feet", y, m), K)] + cnt("air", -K)
            terms += [(n.at("enemy", y, m + 1), 4), (n.at("enemy", y, m + 2), 4), (n.at("enemy", y, m + 3), 1)]
            if o["ceiling"]:
                terms += [(n.at("solid", y - 3, m + d), -1) for d in (0, 1, 2)]
            for r in range(y + 1, 13):  # 4+ rows lower (he is on a 4-high pipe: a long fall): from further away
                terms += [(n.at("enemy", r, m + d), 4) for d in (o["ledge_zone"] if r < y + 4 else o["high_zone"])]
            n.unit(f"eng{y}_{m}", terms, -K, out=1)
    # EN_A(y, m): clearly in the air at (y, m): keep A down while an enemy at his row or lower is 2-4 columns
    # ahead (letting go now would bring him down just in front of it); with enemies only nearer, let go.
    for y in range(13):
        for m in o["cols"]:
            terms = [(n.at("feet", y, m), K)] + cnt("airv", K)
            for r in range(y, 13):  # 5+ rows lower (he jumped off a pipe): hold as long as anything is below/ahead
                terms += [(n.at("enemy", r, m + d), 1) for d in (o["air_zone"] if r < y + 5 else o["high_zone"])]
            n.unit(f"ena{y}_{m}", terms, -2 * K, out=1)
    # EMERGENCY. LANDED costs one decision, and that is fatal when he comes down 1-2 columns in front of an enemy.
    # EM1(m): first look on the ground row (10) after a fall and an enemy 1-2 columns ahead on that row: +200
    # cancels LANDED, so the jump is tried at once (after a long jump this look is after the touchdown).
    # EM2(m): one decision later he is still on the ground and EM1 held a decision ago (same test on the frame
    # before): the press came before the touchdown and A is blocked -> -200 = one decision without A, then jump.
    for m in o["cols"]:
        zone = [(n.at("enemy", 10, m + d), 1) for d in o["emergency"]]
        n.unit(f"em1_{m}", [(n.at("feet", 10, m), K)] + cnt("air_prev", K) + cnt("air", -K) + zone, -2 * K, out=200)
        zone = [(n.at("enemy_prev", 10, m + d), 1) for d in o["emergency"]]
        n.unit(f"em2_{m}", [(n.at("feet_prev", 10, m), K)] + cnt("air_prev2", K) + cnt("air_prev", -K)
               + cnt("air", -K) + zone, -2 * K, out=-200)
    n.save(path, q1_bias=-0.5)
    return n


if __name__ == "__main__":
    build(sys.argv[1] if len(sys.argv) > 1 else "work/try4.npz")
