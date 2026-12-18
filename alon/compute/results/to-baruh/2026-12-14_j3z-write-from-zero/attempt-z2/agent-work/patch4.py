p = "work/design4.py"
s = open(p, encoding="utf-8").read()
s = s.replace('"""Design 3 = design 2 + three narrow additions.  python work/design3.py -> work/try3.npz\nRules are explained in work/why2.md and work/why3.md.',
              '"""Design 4 = design 3 + pre-hop before the 3-wide pit + press at once after a stomp bounce.\npython work/design4.py -> work/try4.npz.   Rules are explained in work/why2.md, why3.md, why4.md.')
s = s.replace('QUICK_ROWS = ()                # (quick press: tried on recorded maps, not used - see why3.md)',
              'GROUND = 10                    # Mario row when he stands on the ground')
# conv1: replace GL by GL2
s = s.replace('''    # GL "just came down": Mario here, solid below, and one decision ago he was one row higher
    n.conv1("GL", [(T0, MARIO, 0, 0, 1), (T0, SOLID, 1, 0, 1)] + row3(T1, MARIO, -1, 1), bias=-2)
''', '''    # GL2 "came down slowly": Mario here, solid below, and he was one row higher both 1 and 2 decisions ago
    #     (that is what the end of a stomp bounce looks like; a real fall crosses a row per decision)
    n.conv1("GL2", [(T0, MARIO, 0, 0, 1), (T0, SOLID, 1, 0, 1)] + row3(T1, MARIO, -1, 1) + row3(T2, MARIO, -1, 1), bias=-3)
''')
s = s.replace('    n.carry("GL", [("GL", 1)])\n', '    n.carry("GL2", [("GL2", 1)])\n')
s = s.replace('''            # QUICK PRESS (new): I have just come down onto the ground (one row higher a decision ago) and an enemy is
            # in the very next cell: waiting one more decision is certain death, so press at once.
            if r in QUICK_ROWS:
                n.rule("quick", "GL", r, c, [("E", r, c + 1, 1)])
''', '''            if r == GROUND:
                # PRE-HOP (new): on the ground, a pit exactly 5, 6 AND 7 columns ahead (= the 3-wide pit, 73-80 px
                # away): start a 1-decision hop now. It lands 29-36 px before the edge, well before the real jump, and
                # while he is in the air a forced random A cannot start a hop from the 37-50 px zone, from which
                # neither a hop nor a full jump gets him across.
                n.rule("prehop", "GJ", r, c, [("PIT", 12, c + d, 1) for d in (5, 6, 7)], bias=-2.0)
                # BOUNCE PRESS (new): just down from a stomp bounce and an enemy in the very next cell: press at once
                # (waiting for the usual "stood here one decision" is too late there).
                n.rule("bounce", "GL2", r, c, [("E", r, c + 1, 1)])
''')
s = s.replace('''               ledge=False, quick=False)''', '''               ledge=False, prehop=False, bounce=False)''')
s = s.replace('''            if r in QUICK_ROWS:
                out["quick"] = below and near(M1, r - 1, c) and at(E, r, c + 1)
''', '''            if r == GROUND:
                out["prehop"] = gj and all(pit(S, c + d) for d in (5, 6, 7))
                out["bounce"] = below and near(M1, r - 1, c) and near(M2, r - 1, c) and at(E, r, c + 1)
''')
s = s.replace('n.save("work/try3.npz")', 'n.save("work/try4.npz")')
open(p, "w", encoding="utf-8").write(s)
