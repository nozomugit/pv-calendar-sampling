import numpy as np, pandas as pd
from sklearn.model_selection import GroupKFold

def year(y):
    f = f'a{y}-{y+1}.zip'
    d = pd.read_csv(f, skiprows=1,
        usecols=range(53), encoding='latin1')
    d.columns = [*'ikpct', *range(48)]
    fmt = '%d-%b-%y' if y==2010 else '%d/%m/%Y'
    d.t = pd.to_datetime(d.t, format=fmt)
    t = d.t.dt
    d = d[~((t.month==2) & (t.day==29))]
    idx = pd.MultiIndex.from_product(
        [range(1,301), sorted(d.t.unique())])
    def get(c):
        z = d[d.c==c].set_index(['i','t'])
        h = z[list(range(48))]
        if c=='GG': h = h.div(z.k, axis=0)
        a = 0 if c=='CL' else np.nan
        h = h.reindex(idx, fill_value=a)
        return h.to_numpy().reshape(300,365,48)
    pc = d.groupby('i').p.first().to_numpy()
    return get('GC')+get('CL'),get('GG'),pc

a,b,g = zip(*map(year, [2010,2011,2012]))
a,b = np.array(a),np.array(b)
ok = np.isfinite(a+b).all((0,2,3))
a,b = a[:,ok],b[:,ok]
pc = g[0][ok]
cv = list(GroupKFold(5).split(pc,groups=pc))
z = a[1:].copy()
z[:,:,:,22:26] += 1
def savings(k):
    h = b[1:]*k
    return (.25*np.minimum(z,h)
            +.05*h).sum((2,3))
y,v = np.stack(list(map(savings,range(9))),-1)
cost = 160*np.arange(9)
v -= cost
best = v.max(1)
print('Optimum',best.mean())
q = a[:2].sum(3)
h = a[:2,:,:,18:32].sum(3)
def loss(w):
    u = q[:,:,w]
    x = np.stack([u.mean(2)/48,
        h[:,:,w].mean(2)/14,u.std(2)],-1)
    pred = np.empty_like(y)
    for i,j in cv:
        p = x[0,i]
        m,s = p.mean(0),p.std(0)
        p = (p-m)/s
        t = y[i].mean(0)
        r = p.T@p + 10*np.eye(3)
        coef = np.linalg.solve(r,p.T@(y[i]-t))
        pred[j] = t + ((x[1,j]-m)/s)@coef
    k = (pred-cost).argmax(1)
    return best-v[np.arange(len(k)),k]

def rotate(j):
    st = np.arange(j)*365//j
    w = st[:,None]+np.arange(30//j)
    n = 365//np.gcd(365,j)
    return np.mean([loss((w.ravel()+s)%365)
                    for s in range(n)],axis=0)
for j in [1,5,30]:
    r = rotate(j)
    print(j,r.mean(),100*r.mean()/best.mean())
print('Full',loss(np.arange(365)).mean())
