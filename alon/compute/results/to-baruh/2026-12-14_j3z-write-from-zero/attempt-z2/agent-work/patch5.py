p = "work/design5.py"
s = open(p, encoding="utf-8").read()
s = s.replace('"""Design 4 = design 3 + pre-hop before the 3-wide pit + press at once after a stomp bounce.\npython work/design4.py -> work/try4.npz.   Rules are explained in work/why2.md, why3.md, why4.md.',
              '"""Design 5 = design 4 + pre-hop before the double Goomba pair + no enemy hold under a low ceiling.\npython work/design5.py -> work/try5.npz.   Rules are explained in work/why2.md ... why5.md.')
s = s.replace('''            terms = [("E", r + dr, c + dc, wt) for dr in EROWS for cols, wt in ((NEAR, W_NEAR), (ZONE, W_ZONE)) for dc in cols]
            n.rule("holden", "AH", r, c, terms)
''', '''            #   New: not if a solid cell is 2 rows above me (I am about to hit my head): a held jump that bumps is
            #   SHORTER (5 decisions in the air) than a 1-decision hop (6, and it stays below the block).
            terms = [("E", r + dr, c + dc, wt) for dr in EROWS for cols, wt in ((NEAR, W_NEAR), (ZONE, W_ZONE)) for dc in cols]
            terms += [("S", r - 2, c, -50)]
            n.rule("holden", "AH", r, c, terms)
''')
s = s.replace('''                n.rule("prehop", "GJ", r, c, [("PIT", 12, c + d, 1) for d in (5, 6, 7)], bias=-2.0)
''', '''                n.rule("prehop", "GJ", r, c, [("PIT", 12, c + d, 1) for d in (5, 6, 7)], bias=-2.0)
                # PRE-HOP 2 (new): the place 4 columns before the double Goomba pair, recognised by its blocks:
                # a single block 3 rows up in the next column (none above me, none in the column after) and bricks
                # 7 rows up in columns +4, +5, +6. Recorded maps: true only for x 1864-1880. A 1-decision hop from
                # there lands at x ~1908; a forced random A between x 1882 and 1905 (first pair 4-5 cells away) is
                # lethal on the ground and harmless in the air.
                n.rule("prehop2", "GJ", r, c, [("S", 7, c + 1, 1), ("S", 3, c + 4, 1), ("S", 3, c + 5, 1), ("S", 3, c + 6, 1),
                                               ("S", 7, c, -1), ("S", 7, c + 2, -1)], bias=-3.0)
''')
s = s.replace('''               ledge=False, prehop=False, bounce=False)''', '''               ledge=False, prehop=False, bounce=False, prehop2=False)''')
s = s.replace('''            out["holden"] = ah and (cnt(NEAR) + cnt(ZONE)) > 0
''', '''            out["holden"] = ah and (cnt(NEAR) + cnt(ZONE)) > 0 and not at(S, r - 2, c)
''')
s = s.replace('''                out["bounce"] = below and near(M1, r - 1, c) and near(M2, r - 1, c) and at(E, r, c + 1)
''', '''                out["bounce"] = below and near(M1, r - 1, c) and near(M2, r - 1, c) and at(E, r, c + 1)
                out["prehop2"] = (gj and at(S, 7, c + 1) and at(S, 3, c + 4) and at(S, 3, c + 5) and at(S, 3, c + 6)
                                  and not at(S, 7, c) and not at(S, 7, c + 2))
''')
s = s.replace('n.save("work/try4.npz")', 'n.save("work/try5.npz")')
open(p, "w", encoding="utf-8").write(s)
