p = "work/design2.py"
s = open(p, encoding="utf-8").read()
s = s.replace("out_weight=-10.0, bias=-2.0)", "out_weight=-50.0, bias=-2.0)")
s = s.replace("# LET GO (output weight -10, overrules the holds)", "# LET GO (output weight -50, overrules the holds)")
s = s.replace('''if __name__ == "__main__":''', '''def action(o):
    """the action that follows from the rules: any reason to press/hold, unless 'let go' overrules"""
    return any(v for k, v in o.items() if k != "letgo") and not o["letgo"]


if __name__ == "__main__":''')
open(p, "w", encoding="utf-8").write(s)
p = "work/check2.py"
s = open(p, encoding="utf-8").read()
s = s.replace("    want_a = np.array([any(r.values()) for r in refs])",
              "    act_of = getattr(design, 'action', lambda r: any(r.values()))\n    want_a = np.array([act_of(r) for r in refs])")
open(p, "w", encoding="utf-8").write(s)
