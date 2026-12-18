p = "work/design6.py"
s = open(p, encoding="utf-8").read()
s = s.replace('''            # LOW CEILING (new, output weight -50 like "let go"): rising, solid 2 rows above me AND 2 rows above the next
            # column (a ceiling at least 2 blocks wide, so I cannot slip past it) -> release. A held jump that bumps
            # is SHORTER (5 decisions in the air) than a 1-decision hop (6; it stays below the blocks).
            if r in CEIL_ROWS:
                n.rule("ceiling", "AH", r, c, [("S", r - 2, c, 1), ("S", r - 2, c + 1, 1)], out_weight=-50.0, bias=-1.0)
''', '''            # LOW CEILING (output weight -50 like "let go"): rising, solid 2 rows above me AND above the columns before
            # and after me (inside a ceiling at least 3 blocks wide) -> release. A held jump that bumps is SHORTER
            # (5 decisions in the air) than a 1-decision hop (6; it stays below the blocks).
            if r in CEIL_ROWS:
                n.rule("ceiling", "AH", r, c, [("S", r - 2, c - 1, 1), ("S", r - 2, c, 1), ("S", r - 2, c + 1, 1)],
                       out_weight=-50.0, bias=-2.0)
                # PRE-HOP 3, second decision: still under the first of the four blocks -> keep A down, so that this
                # hop bumps and is down after 5 decisions (x ~2718), one decision before the usual press at the pair.
                n.rule("prehop3h", "AH", r, c, [("S", 7, c + d, 1) for d in (0, 1, 2, 3)] + [("S", 7, c - 1, -1), ("S", 7, c + 4, -1)],
                       bias=-3.0)
''')
s = s.replace('''               ledge=False, prehop=False, bounce=False, prehop2=False, ceiling=False, prehop3=False)''',
              '''               ledge=False, prehop=False, bounce=False, prehop2=False, ceiling=False, prehop3=False, prehop3h=False)''')
s = s.replace('''                out["ceiling"] = ah and at(S, r - 2, c) and at(S, r - 2, c + 1)
''', '''                out["ceiling"] = ah and at(S, r - 2, c - 1) and at(S, r - 2, c) and at(S, r - 2, c + 1)
                out["prehop3h"] = (ah and all(at(S, 7, c + d) for d in (0, 1, 2, 3))
                                   and not at(S, 7, c - 1) and not at(S, 7, c + 4))
''')
open(p, "w", encoding="utf-8").write(s)
