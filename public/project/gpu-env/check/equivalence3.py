import sys; sys.argv=["x"]; exec(open("check/equivalence.py").read().split("for name, s in zip")[0])
e0 = gym_super_mario_bros.make("SuperMarioBros-1-1-v0"); e0.reset(seed=0); R0 = np.array(e0.unwrapped.ram, dtype=np.uint8).copy(); e0.close()
def nesle(seq):
    b = CudaBatch(1, 4, ROM, STATE); b.reset()
    diff = np.nonzero(b.ram()[0] != R0)[0]
    for a in diff: b.poke_ram(int(a), int(R0[a]))
    assert (b.ram()[0] == R0).all()
    out = [{k: f(b.ram()[0]) for k, f in F.items()}]
    for a in seq:
        b.step(np.array([a], np.uint8), render_frame=False, copy_obs=False)
        out.append({k: f(b.ram()[0]) for k, f in F.items()})
    return out, len(diff)
rng = np.random.default_rng(1)
seqs += [rng.choice(np.array([0x00,0x80,0x81,0x82,0x83,0x01,0x40], np.uint8), 2000) for _ in range(3)]
ok = 0
for name, s in zip(("hold right","right / right+jump","7 random A","7 random B","7 random C","7 random D"), seqs):
    p = nespy(s); g, nd = nesle(s); n = min(len(p), len(g))
    K=[k for k in F if k!="frame"]; bad = next((i for i in range(n) if any(p[i][k]!=g[i][k] for k in K)), None); fd=next((i for i in range(n) if p[i]["frame"]!=g[i]["frame"]),None); lens=(len(p)-1,len(g)-1)
    print(f"{name}: {nd} RAM bytes copied, nes-py ran {len(p)-1} steps, first gameplay difference at step {bad} (frame counter from {fd})" + ("" if bad is None else f": {p[bad]} vs {g[bad]}"))
    ok += bad is None
print("identical sequences:", ok, "of", len(seqs))
