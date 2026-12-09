exec(open("check/export_test.py").read().split("for lv in (")[0])
LEVELS = [f"{w}-{s}" for w in range(1, 9) for s in range(1, 5)]
def make_state2(lv):
    w, s = map(int, lv.split("-"))
    e = gym_super_mario_bros.make(f"SuperMarioBros-{lv}-v0"); e.reset(seed=0); R = np.array(e.unwrapped.ram, np.uint8); area = int(R[AREA]) + 1; e.close()
    b, n = boot(w, s, area); k = 0
    while not ready(b.ram()[0]) and k < 600:
        b.step(np.array([0], np.uint8), render_frame=False, copy_obs=False); b.poke_ram(0x7A0, 0); k += 1
    for a in np.nonzero(b.ram()[0] != R)[0]: b.poke_ram(int(a), int(R[a]))
    assert (b.ram()[0] == R).all()
    data = bytes(b.export_fcs(0)); open(f"states/{lv}.fcs", "wb").write(data); return data
out = []
for lv in LEVELS:
    d = make_state2(lv); r = [compare(lv, d, 500, sd) for sd in (3, 4)]
    ok = all(x[2] is None for x in r)
    out.append((lv, ok)); print(f"{lv}: RAM differing at start {r[0][0]}; steps {[x[1] for x in r]}; first gameplay difference {[x[2] for x in r]}")
print("identical gameplay:", sum(o for _, o in out), "of", len(out), "| not:", [l for l, o in out if not o])
