import sys; sys.path.insert(0,"work")
from lib import *; from lab import labels
import edits
def report(call):
    t, r = load(call); L = labels(t)
    H = t["hidden"]; act = t["action"]; ep = t["episode"]; x = t["x_before"]; n = len(act)
    bs = H[:,edits.BB].sum(1)
    A = edits.A_ACT; isA = np.isin(act, A)
    print(f"=== call {call}: score {r['score']} median {r['median']} flags {r['finished_level']} decisions {n}")
    ends = sorted((e["max_x"], e["end"], e["length"], e["episode"]) for e in r["episodes"])
    bins = [(0,400,"first Goombas"),(400,640,"pipes 1-2"),(640,740,"Goomba / pipe 3"),(740,920,"pipe 4"),(920,1150,"pit 1"),(1150,1430,"pit 2"),(1430,1560,"Goombas 1500"),(1560,1850,"Koopa/Goombas"),(1850,2140,"Goombas 2000"),(2140,2300,"stairs 1"),(2300,2500,"stairs 2 pit"),(2500,3100,"end zone"),(3100,4000,"flag")]
    for a,b,name in bins:
        es = [e for e in ends if a <= e[0] < b]
        if es: print(f"   x {a:4d}-{b:4d} {name:16s}: {len(es):2d}  " + " ".join(f"{e[0]}{'T' if e[1]=='time_limit' else ''}" for e in es))
    land = [i for i in range(1,n) if ep[i]==ep[i-1] and L["has_m"][i] and L["has_m"][i-1] and L["ground"][i] and L["air"][i-1]]
    held = [i for i in land if isA[i-1]]
    print(f"   landings {len(land)}, with A held {len(held)} ({len(held)/max(len(land),1):.0%}); normal-regime only: {sum(bs[i-1]>150 for i in held)}/{sum(bs[i-1]>150 for i in land)}")
    fz = L["same4"]
    print(f"   frozen decisions {fz.sum()} ({fz.mean():.1%}); silent (bb<5) {(bs<5).sum()}; mean decisions per episode {n/30:.0f}")
    g = ~t["random"]
    print("   greedy action histogram:", np.bincount(act[g], minlength=12))
if __name__ == "__main__":
    for c in sys.argv[1:]: report(c)
