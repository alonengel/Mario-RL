p = "work/design3.py"
s = open(p, encoding="utf-8").read()
s = s.replace("LEDGE_ROWS, LEDGE_COLS = range(6, 9), range(5, 13)   # standing on a pipe top (2, 3 or 4 high)",
              "LEDGE_ROWS, LEDGE_COLS = (7,), range(4, 14)   # standing on the top of the 3-high pipe")
s = s.replace("QUICK_ROWS = (10,)             # \"quick press\" only on the ground row", "QUICK_ROWS = ()                # (quick press: tried on recorded maps, not used - see why3.md)")
open(p, "w", encoding="utf-8").write(s)
