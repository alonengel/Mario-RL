p = "work/design7.py"
s = open(p, encoding="utf-8").read()
s = s.replace('"""Design 6 = design 5 + pre-hop under the four low blocks before the last Goomba pair.\npython work/design6.py -> work/try6.npz.   Rules are explained in work/why2.md ... why6.md.',
              '"""Design 7 = design 6 + an earlier first chance at the 2-wide pits.\npython work/design7.py -> work/try7.npz.   Rules are explained in work/why2.md ... why7.md.')
s = s.replace('''CEIL_ROWS = (9,)               # first row of a jump from the ground (the low blocks are in row 7)
''', '''CEIL_ROWS = (9,)               # first row of a jump from the ground (the low blocks are in row 7)
SC = range(5, 13)              # Mario columns for the special-place rules (he is in column 7-11 at all of them)
''')
# new conv1 detectors
s = s.replace('''    # WP "press for a wall"''', '''    # PIT3: no ground in this column three decisions ago (row 12).
    n.conv1("PIT3", [(T3, SOLID, 0, 0, -1), (T3, SOLID, -1, 0, -1)], bias=1)
    # G3, at the cell where Mario stood THREE decisions ago (solid below him in that frame); he is in that row now and
    #     was one decision ago (so he has been walking on the flat since).
    n.conv1("G3", [(T3, MARIO, 0, 0, 1), (T3, SOLID, 1, 0, 1)] + row3(T0, MARIO, 0, 1) + row3(T1, MARIO, 0, 1), bias=-3)
    # WP "press for a wall"''')
s = s.replace('''    n.carry("GL2", [("GL2", 1)])
''', '''    n.carry("GL2", [("GL2", 1)])
    n.carry("PIT3", [("PIT3", 1)])
    n.carry("G3", [("G3", 1)])
''')
s = s.replace('''            if r in PITPRESS_ROWS:
                n.rule("pitpress", "G1", r, c, [("PIT1", 12, c + 1, 1)])
''', '''            if r in PITPRESS_ROWS:
                n.rule("pitpress", "G1", r, c, [("PIT1", 12, c + 1, 1)])
                # PIT EARLY (new): three decisions ago I stood at (r, c) and a 2-wide pit began 2 columns ahead (pit in
                # +2, none in +4). I have walked 21 px since, so my centre is now at least 5 px into the last ground
                # column: press. When a map falls on 5-6 px this is one decision before the usual press, which then
                # still exists as a second chance; a 1-decision hop from there already clears a 2-wide pit.
                n.rule("pitearly", "G3", r, c, [("PIT3", 12, c + 2, 1), ("PIT3", 12, c + 4, -1)])
''')
# restrict special rules to SC columns
s = s.replace('''            if r in CEIL_ROWS:
                n.rule("ceiling", "AH", r, c,''', '''            if r in CEIL_ROWS and c in SC:
                n.rule("ceiling", "AH", r, c,''')
s = s.replace('''            if r == GROUND:
                # PRE-HOP (new)''', '''            if r == GROUND and c in SC:
                # PRE-HOP (new)''')
s = s.replace('''               ledge=False, prehop=False, bounce=False, prehop2=False, ceiling=False, prehop3=False, prehop3h=False)''',
              '''               ledge=False, prehop=False, bounce=False, prehop2=False, ceiling=False, prehop3=False, prehop3h=False,
               pitearly=False)''')
s = s.replace('''            if r in CEIL_ROWS:
                out["ceiling"] = ah and''', '''            if r in CEIL_ROWS and c in SC:
                out["ceiling"] = ah and''')
s = s.replace('''            if r == GROUND:
                out["prehop"] = gj and''', '''            if r == GROUND and c in SC:
                out["prehop"] = gj and''')
s = s.replace('''    ys, xs = np.nonzero(M1)
    if len(ys):
        r = int(ys.max()); c = int(xs[ys.argmax()])           # lowest Mario cell one decision ago''', '''    ys, xs = np.nonzero(M3)
    if len(ys):
        r = int(ys.max()); c = int(xs[ys.argmax()])           # lowest Mario cell three decisions ago
        if r in PITPRESS_ROWS and c in MC:
            S3 = stack[0] == 1
            g3 = at(S3, r + 1, c) and near(M0, r, c) and near(M1, r, c)
            out["pitearly"] = g3 and pit(S3, c + 2) and not pit(S3, c + 4)
    ys, xs = np.nonzero(M1)
    if len(ys):
        r = int(ys.max()); c = int(xs[ys.argmax()])           # lowest Mario cell one decision ago''')
s = s.replace('n.save("work/try6.npz")', 'n.save("work/try7.npz")')
open(p, "w", encoding="utf-8").write(s)
