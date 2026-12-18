p = "work/design7.py"
s = open(p, encoding="utf-8").read()
s = s.replace('''                # PIT EARLY (new): three decisions ago I stood at (r, c) and a 2-wide pit began 2 columns ahead (pit in
                # +2, none in +4).''', '''                # PIT EARLY (new): three decisions ago I stood at (r, c) and a 2-wide pit began 2 columns ahead (pit in
                # +2, none in +1 and +4).''')
s = s.replace('''                n.rule("pitearly", "G3", r, c, [("PIT3", 12, c + 2, 1), ("PIT3", 12, c + 4, -1)])''',
              '''                n.rule("pitearly", "G3", r, c, [("PIT3", 12, c + 2, 1), ("PIT3", 12, c + 4, -1), ("PIT3", 12, c + 1, -1)])''')
s = s.replace('''            out["pitearly"] = g3 and pit(S3, c + 2) and not pit(S3, c + 4)''',
              '''            out["pitearly"] = g3 and pit(S3, c + 2) and not pit(S3, c + 4) and not pit(S3, c + 1)''')
open(p, "w", encoding="utf-8").write(s)
