"""Network 7. See why7.md. Every number is a design choice explained there; nothing is fitted or searched."""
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
             cols=range(2, 14), emergency=(1, 2, 3), air_high_from=4, air_high_zone=(0, 1, 2, 3, 4, 5, 6),
             bounce=(1, 2))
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
    n.conv1("solid_prev2", [(PREV2, SOLID, 0, 0, 1)])
    n.conv1("air_prev3", feet(PREV3) + [(PREV3, SOLID, 1, 0, -1)])
    n.conv1("wadj", feet(NEW) + [(NEW, SOLID, 0, 1, 1)], bias=-1)
    n.conv1("wdiag", feet(NEW) + [(NEW, SOLID, 1, 0, -1), (NEW, SOLID, 1, 1, 1)], bias=-1)
    # ---------------- conv2 ----------------
    for name in ("feet", "solid", "enemy", "feet_prev", "solid_prev", "enemy_prev", "solid_prev2"):
        n.pass_full(name)
    for name in ("air", "air_prev", "air_prev2", "air_prev3", "airv", "wadj", "wdiag"):
        n.pass_pool(name)
    pass_rows(n, "feet_prev2")
    pass_rows(n, "feet_prev3")
    cnt = lambda name, wt: [(i, wt) for i in n.count(name)]
    col = lambda name, m, wt, y0=0: [(n.at(name, y, m), wt) for y in range(y0, 13)]
    # ---------------- Linear 6: rules ----------------
    BIG = -100
    n.unit("wadj", cnt("wadj", 1), 0, out=1)
    n.unit("wdiag", cnt("wdiag", 1), 0, out=1)
    # LANDING. First look with solid under him after a look without. Recorded landings (work/landstat.py, calls
    # 001-004): if he dropped exactly 1 row in the last decision and was at least 2 rows up two decisions ago,
    # a press on this look starts a jump (159 of 163); after a 2-row drop it mostly does not (8 of 27: he is still
    # in the air and the press blocks A), and with no drop (stairs, bounces) it is uncertain. So: one decision
    # without A unless the fall pattern is the good one.
    K2 = 30
    land = cnt("air_prev", K2) + cnt("air", -K2)
    n.unit("land_2rows", land + row_terms(n, "feet", 1) + row_terms(n, "feet_prev", -1), -K2 - 1, out=BIG)
    n.unit("land_0rows", land + row_terms(n, "feet", -1) + row_terms(n, "feet_prev", 1), -K2 + 1, out=BIG)
    n.unit("land_short", land + row_terms(n, "feet", -1) + row_terms(n, "feet_prev2", 1), -K2 + 2, out=BIG)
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
    K = 20
    # PA_top1(m): he was standing in row 6 (the top of the stairs) a decision ago, is in row 5 now, and the hole
    # is under him or 1-2 columns ahead: a jump has just started on the plateau (planned or random) -> hold A.
    # PA_top2(m): in the air in rows 0-4 with the hole 1-2 columns ahead -> hold A. A hop from the 3rd step that
    # was let go in row 5 is not changed by this (A pressed again does nothing), but a jump that is still being
    # held becomes a full one and clears the 2-wide hole; the short one comes down in it.
    for m in o["cols"]:
        hole = [(n.at("solid", 11, m + d), -1) for d in (0, 1, 2)]
        was_on_top = [(n.at("feet_prev", 6, x), K) for x in range(16)] + cnt("air_prev", -K)
        n.unit(f"pat1_{m}", [(n.at("feet", 5, m), K)] + was_on_top + hole, -2 * K + 3 - sum(m + d > 15 for d in (0, 1, 2)), out=1)
        terms = [(n.at("feet", y, m), 2) for y in range(6)] + cnt("air", 2) + [(n.at("solid", 11, m + d), -1) for d in (1, 2)]
        n.unit(f"pat2_{m}", terms, -2 - sum(m + d > 15 for d in (1, 2)), out=1)
        # pat3(m): in the air in rows 0-5, the hole starts exactly 3 columns ahead and that screen column was still
        # ground 2 frames ago: the screen has scrolled, so he is moving fast (a jump from the wall of the 3rd step
        # does not scroll the screen) and will pass the plateau -> hold A.
        if m + 3 <= 15:
            terms = [(n.at("feet", y, m), K) for y in range(6)] + cnt("air", K)
            terms += [(n.at("solid", 11, m + 3), -1), (n.at("solid", 11, m + 2), 1), (n.at("solid_prev2", 11, m + 3), 1)]
            n.unit(f"pat3_{m}", terms, -2 * K - 1, out=1)
    # PA3(m): in the air in rows 7-10, a hole starts 3 columns ahead and is only 2 wide (ground again at m + 5):
    # hold A. A (random) hop from there lands on the edge of the hole; the full jump clears a 2-wide hole but not
    # the 3-wide one, so the 3-wide one is left out.
    for m in o["cols"]:
        if m + 5 > 15:
            continue
        terms = [(n.at("feet", y, m), K) for y in range(7, 11)] + cnt("air", K)
        terms += [(n.at("solid", 11, m + 3), -1), (n.at("solid", 11, m + 5), 1)]
        n.unit(f"pa3_{m}", terms, -2 * K, out=1)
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
            for r in range(y, 13):  # 4+ rows lower (he jumped off a pipe): hold as long as anything is below/ahead
                zone = o["air_zone"] if r < y + o["air_high_from"] else o["air_high_zone"]
                terms += [(n.at("enemy", r, m + d), 1) for d in zone]
            n.unit(f"ena{y}_{m}", terms, -2 * K, out=1)
    # RETRY(m): a decision ago he made a good landing on the ground row at column m with an enemy 1-3 columns
    # ahead (so A was pressed at once), and he still has solid under him: that press did not start a jump (4 of
    # 163, or A was held down by a random action) -> one decision without A, then the jump can start.
    # "good landing a decision ago" = in row 9 two frames back and in rows 0-8 three frames back.
    base6 = n.rows["feet_prev2"]
    was9 = [((base6 + 1) * 56 + 4 * 8 + c, K) for c in range(8)]             # frame 1: row 9 = 2*4 + 1
    base7 = n.rows["feet_prev3"]
    above8 = [((base7 + a_) * 56 + r * 8 + c, K) for a_ in (0, 1) for r in range(5) for c in range(8) if 2 * r + a_ <= 8]
    for m in o["cols"]:
        zone = [(n.at("enemy_prev", 10, m + d), 1) for d in o["emergency"]]
        n.unit(f"retry_{m}", [(n.at("feet_prev", 10, m), K)] + cnt("air_prev2", K) + cnt("air_prev", -K)
               + cnt("air", -K) + was9 + above8 + zone, -4 * K, out=-200)
    # BOUNCE landing: one row up for the last two decisions (he bounced off a stomped enemy), now on the ground row.
    # `land_short` forbids A there, but in the recordings a press on this look started a jump in 10 of 12 cases,
    # and waiting one decision next to an enemy is fatal. EM_B(m): this landing at column m and an enemy 1-2
    # columns ahead: +200 cancels land_short. RETRY_B(m): the same test one frame back and still solid under him:
    # the press failed -> one decision without A.
    prev9 = [(n.at("feet_prev", 9, x), K) for x in range(16)]
    base7 = n.rows["feet_prev3"]
    was9_0 = [((base7 + 1) * 56 + 4 * 8 + c, K) for c in range(8)]           # frame 0: row 9
    for m in o["cols"]:
        zone = [(n.at("enemy", 10, m + d), 1) for d in o["bounce"]]
        n.unit(f"emb_{m}", [(n.at("feet", 10, m), K)] + cnt("air_prev", K) + cnt("air", -K) + prev9 + was9 + zone,
               -4 * K, out=200)
        zone = [(n.at("enemy_prev", 10, m + d), 1) for d in o["bounce"]]
        n.unit(f"retryb_{m}", [(n.at("feet_prev", 10, m), K)] + cnt("air_prev2", K) + cnt("air_prev", -K)
               + cnt("air", -K) + was9 + was9_0 + zone, -4 * K, out=-200)
    # RETRY3(m): after a landing with a 2-row drop the first look is without A and the second presses. If on the
    # third look he still has solid under him and an enemy was 1-3 columns ahead on the second look, that press
    # did not work (A was held down by a random press on the no-A look): one decision without A.
    # "third look after a 2-row drop": in the air in rows 0-8 three frames back, solid under him in the last 3.
    for m in o["cols"]:
        zone = [(n.at("enemy_prev", 10, m + d), 1) for d in o["emergency"]]
        n.unit(f"retry3_{m}", [(n.at("feet_prev", 10, m), K)] + cnt("air_prev3", K) + cnt("air_prev2", -K)
               + cnt("air_prev", -K) + cnt("air", -K) + above8 + zone, -3 * K, out=-200)
    n.save(path, q1_bias=-0.5)
    return n


if __name__ == "__main__":
    build(sys.argv[1] if len(sys.argv) > 1 else "work/try7.npz")
