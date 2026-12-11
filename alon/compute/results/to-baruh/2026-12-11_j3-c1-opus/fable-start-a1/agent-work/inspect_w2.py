import numpy as np
w = dict(np.load("base.npz"))
W9 = w["9.weight"]; d = W9[1]-W9[0]
W7 = w["7.weight"]; b7=w["7.bias"]
# histogram of |d|
a = np.abs(d)
for t in [0.01,0.02,0.05,0.1,0.2,0.5,1.0]:
    print("units with |d| >", t, int((a>t).sum()))
# W9 magnitude (both) 
s = np.abs(W9).sum(0)
print("units with tiny W9 (sum abs<0.02):", int((s<0.02).sum()))
rn = np.linalg.norm(W7,axis=1)
print("row norm percentiles", np.percentile(rn,[0,5,25,50,75,95,100]))
# spatial structure of 7.weight: energy by (row,col) and by channel
E = (W7.reshape(512,64,7,7)**2)
print("energy by row:", np.round(E.sum((0,1,3))/E.sum(),3))
print("energy by col:", np.round(E.sum((0,1,2))/E.sum(),3))
ch = E.sum((0,2,3))/E.sum()
print("energy by channel top:", np.argsort(ch)[::-1][:20], np.round(np.sort(ch)[::-1][:20],3))
