import sys,statistics as s,json,math
sys.path.insert(0,'public/project/src')
from weight_editing.common import evaluate_checkpoint
from concurrent.futures import ProcessPoolExecutor
P={'wsp_zero':'A:/mario-rl/node-networks/checkpoints/2026-12-14_j3z-write-from-zero/attempt-z1/final-agent/checkpoint_final.pt','ref_hazard':'A:/mario-rl/runs/weight-editing/2026-12-13_c2-references/final-hazard/checkpoint_final.pt'}
P.update({f'map_ddqn_s{i}':None for i in range(3)})
import glob
for i in range(3):
    P[f'map_ddqn_s{i}']=[p for p in glob.glob('A:/mario-rl/node-networks/checkpoints/2026-12-09_j2-object-grid/**/*.pt',recursive=True) if f'grid_ddqn_n3duel_s{i}' in p][0]
def f(k): return k,[(r['max_x'],r['flag_get']) for r in evaluate_checkpoint(P[k],5000,100)['rows']]
if __name__=='__main__':
    with ProcessPoolExecutor(5) as e: out=dict(e.map(f,P))
    json.dump(out,open('A:/mario-rl/runs/master-table-zero/extra-seed5000.json','w'))
    for k,v in out.items():
        x=[a for a,_ in v]; print(k,round(s.mean(x),1),'SE',round(s.stdev(x)/10,1),'median',s.median(x),'flags',sum(int(b) for _,b in v),'/',len(x))
