import numpy as np, json, sys
np.set_printoptions(precision=2, suppress=True, linewidth=220)
call = sys.argv[1] if len(sys.argv)>1 else "000"
d = "log/calls/%s/"%call
res = json.load(open(d+"result.json"))
t = np.load(d+"trace.npz")
ep, st, x, q, a, rnd = t["episode"], t["step"], t["x_before"], t["q"], t["action"], t["random"]
print("score", res["score"], "median", res["median"], "finished", res["finished_level"])
print("total decisions", len(ep))
print("action hist (non-random):", np.bincount(a[~rnd], minlength=12))
print("action hist (random):", np.bincount(a[rnd], minlength=12))
for r in res["episodes"]:
    m = ep==r["episode"]
    xe = x[m]; ae=a[m]; re=rnd[m]
    # final x and last actions
    print("ep %2d start %2d len %4d max_x %4d end %-10s last_x %4d  last12 actions %s  rand %s" % (
        r["episode"], r["start_steps"], r["length"], r["max_x"], r["end"], xe[-1], ae[-12:], re[-12:].astype(int)))
# time spent per x-bin
bins = np.arange(0,3300,50)
h,_ = np.histogram(x,bins)
print("decisions per 50-x bin:")
for b,c in zip(bins[:-1],h):
    if c: print(b, c)
