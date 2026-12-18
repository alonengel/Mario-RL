import re
p = "work/design2.py"
s = open(p, encoding="utf-8").read()
s = s.replace('''NEAR, ZONE, BEYOND = (0, 1, 2), (3, 4, 5), (6,)   # enemy columns ahead of Mario
W_NEAR, W_ZONE, W_BEYOND = 1, 5, -2
PIT_AHEAD = (0, 1, 2, 3)
''', '''NEAR, ZONE, NEXT = (0, 1, 2), (3, 4, 5), 6        # enemy columns ahead of Mario
W_NEAR, W_ZONE = 1, 5
PIT_AHEAD = (0, 1, 2, 3)
PITPRESS_ROWS = range(5, 11)   # rows from which a pit is ever jumped (ground = 10, top of the stairs = 6)
LETGO_ROWS = range(5, 10)      # rows of a Mario who is rising from the ground
''')
s = s.replace('''            # PIT PRESS: one decision ago I stood at (r, c) and the next column had no ground already then
            n.rule("pitpress", "G1", r, c, [("PIT1", 12, c + 1, 1)])
            # HOLD for enemies while rising (enemies in my row or up to 6 rows below):
            #   one 3-5 cells ahead -> hold (letting go now would bring me down just in front of it)
            #   one 0-2 cells ahead -> hold (not yet past it), unless another one is 6-8 cells ahead: then let go,
            #                          come down between the two groups and jump again
            terms = [("E", r + dr, c + dc, wt) for dr in EROWS
                     for cols, wt in ((NEAR, W_NEAR), (ZONE, W_ZONE), (BEYOND, W_BEYOND)) for dc in cols]
            n.rule("holden", "AH", r, c, terms)
''', '''            # PIT PRESS: one decision ago I stood at (r, c) and the next column had no ground already then
            if r in PITPRESS_ROWS:
                n.rule("pitpress", "G1", r, c, [("PIT1", 12, c + 1, 1)])
            # HOLD for enemies while rising (enemies in my row or up to 6 rows below):
            #   one 0-2 cells ahead -> hold (not yet past it)
            #   one 3-5 cells ahead -> hold (letting go now would bring me down just in front of it)
            terms = [("E", r + dr, c + dc, wt) for dr in EROWS for cols, wt in ((NEAR, W_NEAR), (ZONE, W_ZONE)) for dc in cols]
            n.rule("holden", "AH", r, c, terms)
            # LET GO (output weight -10, overrules the holds): rising, an enemy 0-2 cells ahead AND another one exactly
            #   6 cells ahead, none 3-5 ahead, open ground in between (no solid in row 10 in the next 5 columns) and
            #   no pit near: come down between the two groups and jump again, instead of flying on into the second one.
            if r in LETGO_ROWS:
                terms = [("E", r + dr, c + dc, 1) for dr in EROWS for dc in NEAR]
                terms += [("E", r + dr, c + NEXT, 2) for dr in EROWS]
                terms += [("E", r + dr, c + dc, -3) for dr in EROWS for dc in ZONE]
                terms += [("S", 10, c + dc, -3) for dc in range(1, 6)]
                terms += [("PIT", 12, c + d, -3) for d in PIT_AHEAD]
                n.rule("letgo", "AH", r, c, terms, out_weight=-10.0, bias=-2.0)
''')
s = s.replace('''    out = dict(wall=False, wallhold=False, press=False, pitpress=False, holden=False, holdpit=False)
''', '''    out = dict(wall=False, wallhold=False, press=False, pitpress=False, holden=False, holdpit=False, letgo=False)
''')
s = s.replace('''            out["holden"] = ah and (W_NEAR * cnt(NEAR) + W_ZONE * cnt(ZONE) + W_BEYOND * cnt(BEYOND)) > 0
''', '''            out["holden"] = ah and (cnt(NEAR) + cnt(ZONE)) > 0
            if r in LETGO_ROWS:
                wall10 = sum(at(S, 10, c + dc) for dc in range(1, 6))
                pits = sum(pit(S, c + d) for d in PIT_AHEAD)
                out["letgo"] = ah and (cnt(NEAR) + 2 * cnt((NEXT,)) - 3 * cnt(ZONE) - 3 * wall10 - 3 * pits - 2) > 0
''')
s = s.replace('''        if r in MR and c in MC:
            g1 = at(S1, r + 1, c)''', '''        if r in PITPRESS_ROWS and c in MC:
            g1 = at(S1, r + 1, c)''')
open(p, "w", encoding="utf-8").write(s)
