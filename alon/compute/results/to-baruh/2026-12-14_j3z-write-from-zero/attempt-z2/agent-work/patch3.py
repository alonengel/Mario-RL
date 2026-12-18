p = "work/design3.py"
s = open(p, encoding="utf-8").read()
s = s.replace('"""Design 2.  Run from the packet folder:  python work/design2.py   -> work/try2.npz\nRules are explained in work/why2.md.',
              '"""Design 3 = design 2 + three narrow additions.  python work/design3.py -> work/try3.npz\nRules are explained in work/why2.md and work/why3.md.')
s = s.replace('''PITPRESS_ROWS = range(5, 11)   # rows from which a pit is ever jumped (ground = 10, top of the stairs = 6)
LETGO_ROWS = range(5, 10)      # rows of a Mario who is rising from the ground
''', '''PITPRESS_ROWS = range(6, 11)   # rows from which a pit is ever jumped (ground = 10, top of the stairs = 6)
LETGO_ROWS = range(6, 10)      # rows of a Mario who is rising from the ground
LEDGE_ROWS, LEDGE_COLS = range(6, 9), range(5, 13)   # standing on a pipe top (2, 3 or 4 high)
QUICK_ROWS = (10,)             # "quick press" only on the ground row
''')
# new conv1 detector GL + carry
s = s.replace('''    # WP "press for a wall"''', '''    # GL "just came down": Mario here, solid below, and one decision ago he was one row higher
    n.conv1("GL", [(T0, MARIO, 0, 0, 1), (T0, SOLID, 1, 0, 1)] + row3(T1, MARIO, -1, 1), bias=-2)
    # WP "press for a wall"''')
s = s.replace('''    n.carry("WH", [("WH1a", 1), ("WH1b", 1), ("WH2a", 1), ("WH2b", 1)])
''', '''    n.carry("WH", [("WH1a", 1), ("WH1b", 1), ("WH2a", 1), ("WH2b", 1)])
    n.carry("GL", [("GL", 1)])
''')
s = s.replace('''            # HOLD while rising over / before a pit, unless a step top is right below-ahead (hopping up the stairs)
            n.rule("holdpit", "AH", r, c, [("PIT", 12, c + d, 1) for d in PIT_AHEAD] + [("S", r + 1, c + 1, -4)])
''', '''            # HOLD while rising over / before a pit, unless a step top is right below-ahead (hopping up the stairs).
            # New: "- PIT(c+5)": a pit that starts 3 columns ahead and is 3 wide is out of reach of a full jump
            # (84 px); then do not hold, come down before the edge and jump it properly.
            n.rule("holdpit", "AH", r, c, [("PIT", 12, c + d, 1) for d in PIT_AHEAD] + [("PIT", 12, c + 5, -1), ("S", r + 1, c + 1, -4)])
            # LEDGE (new): standing on a pipe top, no floor in the next column, a lone enemy 3-4 cells ahead on lower
            # ground (walking off would land me right in front of it) -> jump off instead and fly over it.
            if r in LEDGE_ROWS and c in LEDGE_COLS:
                terms = [("E", r + dr, c + dc, 1) for dr in range(1, 5) for dc in (3, 4)]
                terms += [("E", r + dr, c + dc, -3) for dr in range(0, 5) for dc in (0, 1, 2)]
                terms += [("S", r + 1, c + 1, -3)]
                n.rule("ledge", "GJ", r, c, terms)
            # QUICK PRESS (new): I have just come down onto the ground (one row higher a decision ago) and an enemy is
            # in the very next cell: waiting one more decision is certain death, so press at once.
            if r in QUICK_ROWS:
                n.rule("quick", "GL", r, c, [("E", r, c + 1, 1)])
''')
s = s.replace('''    out = dict(wall=False, wallhold=False, press=False, pitpress=False, holden=False, holdpit=False, letgo=False)
''', '''    out = dict(wall=False, wallhold=False, press=False, pitpress=False, holden=False, holdpit=False, letgo=False,
               ledge=False, quick=False)
''')
s = s.replace('''            out["holdpit"] = ah and any(pit(S, c + d) for d in PIT_AHEAD) and not at(S, r + 1, c + 1)
''', '''            out["holdpit"] = ah and (sum(pit(S, c + d) for d in PIT_AHEAD) - pit(S, c + 5)) > 0 and not at(S, r + 1, c + 1)
            if r in LEDGE_ROWS and c in LEDGE_COLS:
                lone = sum(at(E, r + dr, c + dc) for dr in range(1, 5) for dc in (3, 4))
                close = sum(at(E, r + dr, c + dc) for dr in range(0, 5) for dc in (0, 1, 2))
                out["ledge"] = gj and lone > 0 and close == 0 and not at(S, r + 1, c + 1)
            if r in QUICK_ROWS:
                out["quick"] = below and near(M1, r - 1, c) and at(E, r, c + 1)
''')
s = s.replace('n.save("work/try2.npz")', 'n.save("work/try3.npz")')
open(p, "w", encoding="utf-8").write(s)
