p = "work/design5.py"
s = open(p, encoding="utf-8").read()
s = s.replace('''            #   New: not if a solid cell is 2 rows above me (I am about to hit my head): a held jump that bumps is
            #   SHORTER (5 decisions in the air) than a 1-decision hop (6, and it stays below the block).
            terms = [("E", r + dr, c + dc, wt) for dr in EROWS for cols, wt in ((NEAR, W_NEAR), (ZONE, W_ZONE)) for dc in cols]
            terms += [("S", r - 2, c, -50)]
            n.rule("holden", "AH", r, c, terms)
''', '''            terms = [("E", r + dr, c + dc, wt) for dr in EROWS for cols, wt in ((NEAR, W_NEAR), (ZONE, W_ZONE)) for dc in cols]
            n.rule("holden", "AH", r, c, terms)
            # LOW CEILING (new, output weight -50 like "let go"): rising, solid 2 rows above me AND 2 rows above the next
            # column (a ceiling at least 2 blocks wide, so I cannot slip past it) -> release. A held jump that bumps
            # is SHORTER (5 decisions in the air) than a 1-decision hop (6; it stays below the blocks).
            if r in CEIL_ROWS:
                n.rule("ceiling", "AH", r, c, [("S", r - 2, c, 1), ("S", r - 2, c + 1, 1)], out_weight=-50.0, bias=-1.0)
''')
s = s.replace('''GROUND = 10                    # Mario row when he stands on the ground
''', '''GROUND = 10                    # Mario row when he stands on the ground
CEIL_ROWS = (9,)               # first row of a jump from the ground (the low blocks are in row 7)
''')
s = s.replace('''               ledge=False, prehop=False, bounce=False, prehop2=False)''', '''               ledge=False, prehop=False, bounce=False, prehop2=False, ceiling=False)''')
s = s.replace('''            out["holden"] = ah and (cnt(NEAR) + cnt(ZONE)) > 0 and not at(S, r - 2, c)
''', '''            out["holden"] = ah and (cnt(NEAR) + cnt(ZONE)) > 0
            if r in CEIL_ROWS:
                out["ceiling"] = ah and at(S, r - 2, c) and at(S, r - 2, c + 1)
''')
s = s.replace('''    return any(v for k, v in o.items() if k != "letgo") and not o["letgo"]''',
              '''    return any(v for k, v in o.items() if k not in ("letgo", "ceiling")) and not o["letgo"] and not o["ceiling"]''')
open(p, "w", encoding="utf-8").write(s)
