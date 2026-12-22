"""Checks on hand-made maps that a version-2 network does what its design says.  No game is played.

Usage:  python work/check2.py NET.npz [ledge=0] [e3=1]
"""
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from mario_tool import forward  # noqa: E402  (only forward() is used)


def frame(mario, solids=(), enemies=(), pits=(), big=False, heights=None):
    g = np.zeros((13, 16), np.uint8)
    g[11:13, :] = 1
    for c in pits:
        if 0 <= c < 16:
            g[11:13, c] = 0
    for col, h in (heights or {}).items():      # a column of h solid cells standing on the ground
        if 0 <= col < 16:
            g[11 - h:11, col] = 1
    for r, c in solids:
        if 0 <= r < 13 and 0 <= c < 16:
            g[r, c] = 1
    for r, c in enemies:
        if 0 <= r < 13 and 0 <= c < 16 and g[r, c] == 0:
            g[r, c] = 2
    if mario is not None:
        r, c = mario
        g[r, c] = 3
        if big and r > 0:
            g[r - 1, c] = 3
    return g


def main(path, ledge=1, e3=0, norise=0, blk=0, run3=0, okg2=0, ledge2=0, sky=0, stair2=0, float1=0, noreason=0, pit3short=0, waitw=0, ledge6=0, brake=0, d3=0):
    w = {k: torch.from_numpy(v) for k, v in np.load(path).items()}
    bad = 0

    def expect(name, frames, want):
        nonlocal bad
        q, _ = forward(w, torch.from_numpy(np.stack(frames)[None].astype(np.uint8)))
        a = int(q.argmax(dim=1).item())
        ok = a in want if isinstance(want, tuple) else a == want
        bad += not ok
        if not ok:
            print(f"FAIL {name}: action {a}, wanted {want}; q[1..4]={q[0, 1:5].numpy().round(2)}")

    for big in (False, True):
        for c in range(1 if ledge2 else 0, 11):
            tag = f"big={big} col={c}"
            kw = dict(big=big)
            P2 = {c + 1: 2, c + 2: 2}                     # a 2-high pipe right of Mario
            expect(f"flat {tag}", [frame((10, c), **kw)] * 4, 1)
            expect(f"wall1 {tag}", [frame((10, c), heights=P2, **kw)] * 4, 2)
            for ke, want in ((4, (2, 4)), (5, (2, 4)), (6, 1 if waitw else 2), (7, 1 if waitw else 2), (8, 2)):
                if c + ke <= 15:
                    expect(f"wall1, enemy beyond at +{ke} {tag}", [frame((10, c), heights=P2, enemies=[(10, c + ke)], **kw)] * 4, want)
            if c + 6 <= 15:
                expect(f"flat, enemy at +6 {tag}", [frame((10, c), enemies=[(10, c + 6)], **kw)] * 4, 1)
            expect(f"wall2 {tag}", [frame((10, c), heights={c + 2: 2, c + 3: 2}, **kw)] * 4, 1)
            expect(f"enemy1 {tag}", [frame((10, c), enemies=[(10, c + 1)], **kw)] * 4, 2)
            expect(f"enemy2 {tag}", [frame((10, c), enemies=[(10, c + 2)], **kw)] * 4, 4 if sky else 2)
            expect(f"enemy3 {tag}", [frame((10, c), enemies=[(10, c + 3)], **kw)] * 4, 4 if sky else (2 if e3 else 1))
            expect(f"enemy4 {tag}", [frame((10, c), enemies=[(10, c + 4)], **kw)] * 4, 3 if sky else 1)
            expect(f"enemy5 {tag}", [frame((10, c), enemies=[(10, c + 5)], **kw)] * 4, 3 if sky else 1)
            expect(f"enemy6 {tag}", [frame((10, c), enemies=[(10, c + 6)], **kw)] * 4, 1)
            for kb in (0, 2, 5):              # a block 3 rows up within 5 columns: no running
                expect(f"enemy4 under block +{kb} {tag}", [frame((10, c), solids=[(7, c + kb), (7, c + kb + 1)], enemies=[(10, c + 4)], **kw)] * 4, 2 if (blk and kb == 2) else 1)
            expect(f"enemy3 under block {tag}", [frame((10, c), solids=[(7, c), (7, c + 1)], enemies=[(10, c + 3)], **kw)] * 4, 2 if e3 else 1)
            if c + 6 <= 15:
              expect(f"enemy4, pit in view {tag}", [frame((10, c), enemies=[(10, c + 4)], pits=[c + 6, c + 7], **kw)] * 4, 1)
            if c + 6 <= 15:
              expect(f"enemy3, pit in view {tag}", [frame((10, c), enemies=[(10, c + 3)], pits=[c + 6, c + 7], **kw)] * 4, 2 if e3 else 1)
            expect(f"enemy4, Mario on a pipe {tag}", [frame((8, c), heights={c - 1: 2, c: 2, c + 1: 2, c + 2: 2}, enemies=[(10, c + 4)], **kw)] * 4, 1)
            expect(f"enemy behind {tag}", [frame((10, c), enemies=[(10, c - 1)], **kw)] * 4, 1)
            expect(f"enemy other row {tag}", [frame((10, c), enemies=[(8, c + 1), (7, c + 3), (8, c + 2)], **kw)] * 4, 1)
            for d in (-1, 1):                             # the window scrolled by a column between maps
                if 0 <= c + d:
                    fs = [frame((10, c + d), enemies=[(10, c + 3 + d)], **kw)] * 3 + [frame((10, c), enemies=[(10, c + 2)], **kw)]
                    expect(f"enemy2 shifted {d} {tag}", fs, 4 if sky else 2)
                    if e3:
                        fs = [frame((10, c + d), enemies=[(10, c + 4 + d)], **kw)] * 3 + [frame((10, c), enemies=[(10, c + 3)], **kw)]
                        expect(f"enemy3 shifted {d} {tag}", fs, 2)
            # a single block 3 rows up, enemy further ahead
            for kb in (2, 3):
                for ke in (3, 4, 5):
                    if c + ke <= 15:
                        fs = [frame((10, c), solids=[(7, c + kb)], enemies=[(10, c + ke)], **kw)] * 4
                        expect(f"block +{kb}, enemy +{ke} {tag}", fs, 2 if (blk or (e3 and ke == 3)) else 1)
                        fs = [frame((10, c), solids=[(7, c + kb), (7, c + 1)], enemies=[(10, c + ke)], **kw)] * 4
                        expect(f"block +{kb} and +1, enemy +{ke} {tag}", fs, 2 if (e3 and ke == 3) else 1)
                        fs = [frame((10, c), solids=[(7, c + kb), (7, c)], enemies=[(10, c + ke)], **kw)] * 4
                        expect(f"block +{kb} and above, enemy +{ke} {tag}", fs, 2 if (e3 and ke == 3) else 1)
                expect(f"block +{kb}, no enemy {tag}", [frame((10, c), solids=[(7, c + kb)], **kw)] * 4, 1)
                expect(f"block +{kb}, enemy +6 {tag}", [frame((10, c), solids=[(7, c + kb)], enemies=[(10, c + 6)], **kw)] * 4, 1)
            expect(f"enemy +4, block elsewhere {tag}", [frame((10, c), solids=[(7, c + 4), (6, c + 2)], enemies=[(10, c + 4)], **kw)] * 4, 1)
            # came up onto a single block at the top of a jump (same row as before, older map one row lower)
            blk1 = [(7, c)]
            onb = frame((6, c), solids=blk1, **kw)
            below = frame((7, c - 1), solids=blk1, **kw) if c >= 1 else None
            if below is not None:
                expect(f"on a block, was lower 2 decisions ago {tag}", [below, below, onb, onb], 1 if (norise or ledge2) else 2)
                expect(f"on a block, was lower 3 decisions ago {tag}", [below, onb, onb, onb], 1 if (norise or ledge2) else 2)
            expect(f"on a block for 4 decisions {tag}", [onb] * 4, 2 if (ledge and not ledge2) else 1)
            # came onto the right half of a pipe at the top of a jump: in the air one decision ago, same row
            pt = {c - 1: 2, c: 2}
            airp, onp = frame((8, c - 1 if c else 0), heights={c: 2, c + 1: 2}, **kw), frame((8, c), heights=pt, **kw)
            if c >= 1:
                # one decision ago he was left of the pipe in the air (map scrolled by one column)
                expect(f"pipe top right, in the air one decision ago {tag}", [airp, airp, frame((8, c), heights={c + 1: 2, c + 2: 2}, **kw), onp],
                       1 if okg2 else 2)
            expect(f"pipe top right, stood one decision ago {tag}", [onp] * 4, 2 if ledge else 1)
            # top of a single stair column (solid all the way down): still a ledge jump
            expect(f"single column top {tag}", [frame((6, c), heights={c: 4, c - 1: 3}, **kw)] * 4, 1 if ledge6 else (2 if ledge else 1))
            # end of a 4-high pipe: with ledge6 jump only if an enemy is ahead on the ground
            P4 = {c - 1: 4, c: 4}
            expect(f"4-high pipe end, nothing ahead {tag}", [frame((6, c), heights=P4, **kw)] * 4, 1 if ledge6 else 2)
            for ke in (1, 4, 7):
                if c + ke <= 15:
                    expect(f"4-high pipe end, enemy +{ke} {tag}", [frame((6, c), heights=P4, enemies=[(10, c + ke)], **kw)] * 4, 2)
            expect(f"3-high pipe end, nothing ahead {tag}", [frame((7, c), heights={c - 1: 3, c: 3}, **kw)] * 4, 2)
            # on a 4-high stair step with the next step ahead: still jump
            expect(f"stair step in row 6 {tag}", [frame((6, c), heights={c - 1: 3, c: 4, c + 1: 5}, **kw)] * 4, 2)
            # pits
            expect(f"pit1 {tag}", [frame((10, c), pits=[c + 1, c + 2], **kw)] * 4, 4)
            expect(f"pit2 {tag}", [frame((10, c), pits=[c + 2, c + 3], **kw)] * 4, 3)
            expect(f"pit3 {tag}", [frame((10, c), pits=[c + 3, c + 4], **kw)] * 4, 3 if run3 else 1)
            expect(f"pit behind {tag}", [frame((10, c), pits=[c - 2, c - 1], **kw)] * 4, 1)
            # centre already over the pit, still in the row of one decision ago -> emergency press
            if c >= 1:
                expect(f"late {tag}", [frame((10, c - 1), pits=[c, c + 1], **kw)] * 3 + [frame((10, c), pits=[c, c + 1], **kw)], 4)
            expect(f"late but falling {tag}", [frame((9, c), pits=[c, c + 1], **kw)] * 3 + [frame((10, c), pits=[c, c + 1], **kw)], 3)
            # pipe top: left half walk; right half jump only if ledge = 1; past the edge (no pit) never
            expect(f"pipe top left {tag}", [frame((8, c), heights={c: 2, c + 1: 2}, **kw)] * 4, 1)
            expect(f"pipe top right {tag}", [frame((8, c), heights={c - 1: 2, c: 2}, **kw)] * 4, 2 if ledge else 1)
            expect(f"past pipe edge {tag}", [frame((8, c), heights={c - 2: 2, c - 1: 2}, **kw)] * 4, 1)
            # landing: no A on the decision of landing, A from the next one on
            H3 = {c + 1: 3, c + 2: 3}
            air2, air, gnd = (frame((r, c), heights=H3, **kw) for r in (8, 9, 10))
            expect(f"landing {tag}", [air2, air2, air, gnd], 1)
            expect(f"landing+1 {tag}", [air2, air, gnd, gnd], 2)
            expect(f"landing+2 {tag}", [air, gnd, gnd, gnd], 2)
            # rising: hold A; apex / falling: release
            expect(f"rise fast {tag}", [frame((r, c), **kw) for r in (10, 9, 8, 7)], 2)
            expect(f"rise 1 {tag}", [frame((10, c), **kw)] * 3 + [frame((9, c), **kw)], 1 if noreason else 2)
            # ... but hold when there is a reason: enemy near, block to climb, wall, or not from the ground
            for d in (-1, 0, 2, 4, 6):
                if c + d >= 0 and c + d <= 15:
                    fs = [frame((10, c), enemies=[(10, c + d)], **kw)] * 3 + [frame((9, c), enemies=[(10, c + d)], **kw)]
                    expect(f"rise 1, enemy {d} {tag}", fs, (2, 4))
            for d in (1, 3):
                fs = [frame((10, c), solids=[(7, c + d)], **kw)] * 3 + [frame((9, c), solids=[(7, c + d)], **kw)]
                expect(f"rise 1, block +{d} {tag}", fs, 1 if noreason == 1 else 2)
                if c + d + 2 <= 15:
                    fs = [frame((10, c), solids=[(7, c + d)], enemies=[(10, c + d + 2)], **kw)] * 3 + [frame((9, c), solids=[(7, c + d)], enemies=[(10, c + d + 2)], **kw)]
                    expect(f"rise 1, block +{d} and enemy {tag}", fs, (2, 4))
            fs = [frame((8, c), heights={c - 1: 2, c: 2, c + 1: 2}, **kw)] * 3 + [frame((7, c), heights={c - 1: 2, c: 2, c + 1: 2}, **kw)]
            expect(f"rise 1 from a pipe top {tag}", fs, 2)
            # a jump that starts on a single floating block / a lone column: short hop when float1
            fs = [frame((6, c), solids=[(7, c)], **kw)] * 3 + [frame((5, c), solids=[(7, c)], **kw)]
            expect(f"rise 1 from a single block {tag}", fs, 1 if float1 else 2)
            fs = [frame((6, c), heights={c: 4, c - 1: 3}, **kw)] * 3 + [frame((5, c), heights={c: 4, c - 1: 3}, **kw)]
            expect(f"rise 1 from a lone stair column {tag}", fs, 2)
            fs = [frame((6, c), solids=[(7, c), (7, c - 1)], **kw)] * 3 + [frame((5, c), solids=[(7, c), (7, c - 1)], **kw)]
            expect(f"rise 1 from the end of a block row {tag}", fs, 2)
            if c >= 1:
                # he has already moved one column past the block when the jump is seen
                fs = [frame((6, c - 1), solids=[(7, c - 1)], **kw)] * 3 + [frame((5, c), solids=[(7, c - 1)], **kw)]
                expect(f"rise 1 just past a single block {tag}", fs, 1 if float1 else 2)
                if c >= 2:
                    fs = [frame((6, c - 1), solids=[(7, c - 1), (7, c - 2)], **kw)] * 3 + [frame((5, c), solids=[(7, c - 1), (7, c - 2)], **kw)]
                    expect(f"rise 1 just past a block row {tag}", fs, 2)
                fs = [frame((8, c - 1), heights={c - 2: 2, c - 1: 2}, **kw)] * 3 + [frame((7, c), heights={c - 2: 2, c - 1: 2}, **kw)]
                expect(f"rise 1 just past a pipe {tag}", fs, 2)
            expect(f"rise slow {tag}", [frame((r, c), **kw) for r in (8, 7, 7, 7)], 2)
            expect(f"apex {tag}", [frame((7, c), **kw)] * 4, 1)
            expect(f"fall {tag}", [frame((r, c), **kw) for r in (6, 6, 7, 8)], 1)
            # rising next to pipes of height 2, 3, 4: hold all the way
            for h in (2, 3, 4):
                H = {c + 1: h, c + 2: h}
                for rows in ((10, 10, 10, 9), (10, 10, 9, 8), (10, 9, 8, 8), (9, 8, 8, 7), (8, 7, 7, 6)):
                    if 11 - rows[3] <= h + 2:
                        expect(f"rise at pipe h{h} {rows} {tag}", [frame((r, c), heights=H, **kw) for r in rows], 2)
            # one decision after the press at a 1-cell step: release (short hop), also when a pit is close
            for k in range(1, 5):                         # Mario stands on step k, step k + 1 is ahead
                st = {c - j: k - j for j in range(0, k)}
                st.update({c + 1: k + 1, c + 2: k + 2})
                r = 10 - k
                fs = [frame((r, c), heights=st, **kw)] * 3 + [frame((r - 1, c), heights=st, **kw)]
                expect(f"stair hop from step {k} {tag}", fs, 1)
                expect(f"stair press on step {k} {tag}", [frame((r, c), heights=st, **kw)] * 4, 2)
            st = {c - 2: 1, c - 1: 2, c: 3, c + 1: 4, c + 2: 4, c + 5: 4, c + 6: 3}      # the stairs before the pit
            pp = [c + 3, c + 4]
            fs = [frame((7, c), heights=st, pits=pp, **kw)] * 3 + [frame((6, c), heights=st, pits=pp, **kw)]
            expect(f"stair hop to the top, pit 3 ahead {tag}", fs, (1, 3))
            fs = [frame((7, c), heights=st, pits=pp, **kw)] * 2 + [frame((6, c), heights=st, pits=pp, **kw), frame((5, c), heights=st, pits=pp, **kw)]
            expect(f"two rows above step 3, pit 3 ahead {tag}", fs, (1, 3) if stair2 else (2, 4))
            st2 = {c - 3: 1, c - 2: 2, c - 1: 3, c: 4, c + 1: 4, c + 4: 4, c + 5: 3}     # on the top, left column
            pp2 = [c + 2, c + 3]
            expect(f"stair top left {tag}", [frame((6, c), heights=st2, pits=pp2, **kw)] * 4, 3)
            fs = [frame((6, c), heights=st2, pits=pp2, **kw)] * 3 + [frame((5, c), heights=st2, pits=pp2, **kw)]
            expect(f"jump from stair top left: hold {tag}", fs, 4)
            st3 = {c - 4: 1, c - 3: 2, c - 2: 3, c - 1: 4, c: 4, c + 3: 4, c + 4: 3}     # on the top, right column
            pp3 = [c + 1, c + 2]
            expect(f"stair top right: jump {tag}", [frame((6, c), heights=st3, pits=pp3, **kw)] * 4, 4)
            fs = [frame((6, c), heights=st3, pits=pp3, **kw)] * 3 + [frame((5, c), heights=st3, pits=pp3, **kw)]
            expect(f"jump from stair top right: hold {tag}", fs, 4)
            for k in (0, -1):                             # over a 2-column pit: always hold
                if c + k >= 0:
                    pp2w = [c + k, c + k + 1]
                    fs = [frame((9, c), pits=pp2w, **kw)] * 2 + [frame((8, c), pits=pp2w, **kw), frame((7, c), pits=pp2w, **kw)]
                    expect(f"over a 2-column pit ({k}) {tag}", fs, (2, 4))
            # air brake: the jump is over, Mario low over flat ground, enemy ahead on the ground
            for row in (4, 5, 6, 7, 8, 9):
                for ke in (1, 2, 3, 5, 6):
                    if c + ke <= 15:
                        lo, hi = (3, 5) if row <= 7 else (2, 4)
                        want = 6 if (brake and 5 <= row and lo <= ke <= hi) else 1
                        fs = [frame((row, c), enemies=[(10, c + ke)], **kw)] * 4
                        expect(f"stalled in row {row}, enemy +{ke} {tag}", fs, want)
                        fs = [frame((row - 1, c), enemies=[(10, c + ke)], **kw)] * 2 + [frame((row, c), enemies=[(10, c + ke)], **kw)] * 2
                        expect(f"falling in row {row}, enemy +{ke} {tag}", fs, want)
            # decision of landing with an enemy 1-2 columns ahead
            for ke in (1, 2, 3):
                if c + ke <= 15:
                    fs = [frame((8, c), enemies=[(10, c + ke)], **kw), frame((9, c), enemies=[(10, c + ke)], **kw)] * 1 + [frame((9, c), enemies=[(10, c + ke)], **kw), frame((10, c), enemies=[(10, c + ke)], **kw)]
                    expect(f"landing, enemy +{ke} {tag}", fs, 6 if (brake >= 2 and ke <= 2) else (1, 3))
                    if ke <= 2:
                        fs = [frame((9, c), enemies=[(10, c + ke)], **kw)] * 2 + [frame((10, c), enemies=[(10, c + ke)], **kw)] * 2
                        expect(f"one decision after landing, enemy +{ke} {tag}", fs, (2, 4))
                        fs = [frame((9, c), enemies=[(10, c + ke)], pits=[c - 5, c - 4, c - 3], **kw)] * 3 + [frame((10, c), enemies=[(10, c + ke)], pits=[c - 5, c - 4, c - 3], **kw)]
                        if c - 5 >= 0:
                            expect(f"landing after a pit, enemy +{ke} {tag}", fs, (1, 3))
            if c + 3 <= 15:
                en = [(10, c + 3)]
                fs = [frame((7, c), enemies=en, **kw), frame((6, c), enemies=en, **kw), frame((6, c), enemies=en, **kw), frame((5, c), enemies=en, **kw)]
                expect(f"still rising, enemy +3 {tag}", fs, (2, 4))
                fs = [frame((7, c), enemies=en, **kw), frame((7, c), enemies=en, **kw), frame((6, c), enemies=en, **kw), frame((6, c), enemies=en, **kw)]
                expect(f"rose one decision ago, enemy +3 {tag}", fs, (2, 4))
                expect(f"stalled, enemy +3, pit ahead {tag}", [frame((6, c), enemies=en, pits=[c + 1, c + 2], **kw)] * 4, (1, 3))
                expect(f"stalled, enemy +3, pit behind {tag}", [frame((6, c), enemies=en, pits=[c - 2, c - 1], **kw)] * 4, 1)
                if c - 7 >= 0:
                    expect(f"stalled, enemy +3, pit 7 behind {tag}", [frame((6, c), enemies=en, pits=[c - 7, c - 6, c - 5], **kw)] * 4, 1)
                expect(f"stalled next to a pipe top, enemy +3 {tag}", [frame((6, c), heights={c + 1: 4, c + 2: 4}, enemies=en, **kw)] * 4, 1)
                expect(f"stalled next to a pipe side, enemy +3 {tag}", [frame((7, c), heights={c + 1: 4, c + 2: 4}, enemies=en, **kw)] * 4, 1)
                expect(f"standing on a pipe, enemy +3 {tag}", [frame((7, c), heights={c - 1: 3, c: 3, c + 1: 3}, enemies=en, **kw)] * 4, 1)
                expect(f"stalled, no enemy {tag}", [frame((6, c), **kw)] * 4, 1)
                if c + 5 <= 15:
                    for dw in (1, 2):
                        fs = [frame((5, c), heights={c + dw: 3, c + dw + 1: 3}, enemies=[(10, c + 5)], **kw)] * 4
                        expect(f"stalled, enemy +5 behind a pipe at +{dw} {tag}", fs, 1 if brake >= 3 else (1, 6))
                    fs = [frame((5, c), heights={c + 4: 3, c + 5: 3}, enemies=[(10, c + 3)], **kw)] * 4
                    expect(f"stalled, enemy +3 before a pipe at +4 {tag}", fs, 6 if brake else 1)
                expect(f"stalled, enemy +3 and one behind {tag}", [frame((6, c), enemies=en + [(10, c - 2)], **kw)] * 4, 1 if c >= 2 else (1, 6))
                expect(f"just past a block edge, enemy +3 {tag}", [frame((6, c), solids=[(7, c - 1), (7, c - 2)], enemies=en, **kw)] * 4, 1 if c >= 1 else (1, 6))
            # rising with a 3-wide pit starting k columns ahead
            for k, want in ((7, 1 if noreason else 2), (6, 1), (5, 1), (4, 1), (3, 1 if d3 else (4 if run3 else 2)), (2, 4), (1, 4), (0, (2, 4)), (-1, (1, 3) if pit3short else (2, 4)), (-2, 1 if pit3short else 2)):
                if c + k + 2 <= 15 and c + k >= 0:
                    pp = [c + k, c + k + 1, c + k + 2]
                    fs = [frame((10, c), pits=pp, **kw)] * 3 + [frame((9, c), pits=pp, **kw)]
                    expect(f"rise, pit3 at +{k} {tag}", fs, want)
    expect("no mario", [frame(None)] * 4, 1)
    print("checks failed:", bad)


if __name__ == "__main__":
    kv = dict(a.split("=") for a in sys.argv[2:])
    main(sys.argv[1], **{k: int(v) for k, v in kv.items()})
