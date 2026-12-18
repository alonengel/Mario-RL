p = "work/design6.py"
s = open(p, encoding="utf-8").read()
s = s.replace('"""Design 5 = design 4 + pre-hop before the double Goomba pair + no enemy hold under a low ceiling.\npython work/design5.py -> work/try5.npz.   Rules are explained in work/why2.md ... why5.md.',
              '"""Design 6 = design 5 + pre-hop under the four low blocks before the last Goomba pair.\npython work/design6.py -> work/try6.npz.   Rules are explained in work/why2.md ... why6.md.')
s = s.replace('''                n.rule("prehop2", "GJ", r, c, [("S", 7, c + 1, 1), ("S", 3, c + 4, 1), ("S", 3, c + 5, 1), ("S", 3, c + 6, 1),
                                               ("S", 7, c, -1), ("S", 7, c + 2, -1)], bias=-3.0)
''', '''                n.rule("prehop2", "GJ", r, c, [("S", 7, c + 1, 1), ("S", 3, c + 4, 1), ("S", 3, c + 5, 1), ("S", 3, c + 6, 1),
                                               ("S", 7, c, -1), ("S", 7, c + 2, -1)], bias=-3.0)
                # PRE-HOP 3 (new): standing under the first of exactly four low blocks in a row (block above me and in
                # columns +1, +2, +3, none in -1 and +4). Recorded maps: true only for x 2681-2695, just before the last
                # Goomba pair shows up. A hop from there (the low-ceiling rule keeps it a 1-decision hop) is down at
                # x ~2725; a forced random A between x 2695 and 2716 is lethal on the ground (see why6.md).
                n.rule("prehop3", "GJ", r, c, [("S", 7, c + d, 1) for d in (0, 1, 2, 3)] + [("S", 7, c - 1, -1), ("S", 7, c + 4, -1)],
                       bias=-3.0)
''')
s = s.replace('''               ledge=False, prehop=False, bounce=False, prehop2=False, ceiling=False)''',
              '''               ledge=False, prehop=False, bounce=False, prehop2=False, ceiling=False, prehop3=False)''')
s = s.replace('''                out["prehop2"] = (gj and at(S, 7, c + 1) and at(S, 3, c + 4) and at(S, 3, c + 5) and at(S, 3, c + 6)
                                  and not at(S, 7, c) and not at(S, 7, c + 2))
''', '''                out["prehop2"] = (gj and at(S, 7, c + 1) and at(S, 3, c + 4) and at(S, 3, c + 5) and at(S, 3, c + 6)
                                  and not at(S, 7, c) and not at(S, 7, c + 2))
                out["prehop3"] = (gj and all(at(S, 7, c + d) for d in (0, 1, 2, 3))
                                  and not at(S, 7, c - 1) and not at(S, 7, c + 4))
''')
s = s.replace('n.save("work/try5.npz")', 'n.save("work/try6.npz")')
open(p, "w", encoding="utf-8").write(s)
