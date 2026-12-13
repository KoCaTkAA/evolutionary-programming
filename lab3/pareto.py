import numpy as np

def igd_plus(points, reference, scale):
    points=np.atleast_2d(points); reference=np.atleast_2d(reference)
    scale=np.asarray(scale,dtype=float)
    if not len(points) or not len(reference) or np.any(scale<=0):
        raise ValueError('Nonempty sets and positive scales are required')
    delta=np.maximum((points[None,:,:]-reference[:,None,:])/scale,0)
    return float(np.linalg.norm(delta,axis=2).min(axis=1).mean())


def ranks(f):
    dom=(f[:,None,:]<=f[None,:,:]).all(axis=2)&(f[:,None,:]<f[None,:,:]).any(axis=2)
    count=dom.sum(axis=0); rank=np.full(len(f),-1); k=0
    while (rank<0).any():
        ids=np.where((count==0)&(rank<0))[0]; rank[ids]=k
        count-=dom[ids].sum(axis=0); k+=1
    return rank


def crowding(f,rank):
    dist=np.zeros(len(f))
    for r in np.unique(rank):
        ids=np.where(rank==r)[0]
        if len(ids)<=2: dist[ids]=np.inf; continue
        for k in range(f.shape[1]):
            ordered=ids[np.argsort(f[ids,k],kind='stable')]; span=f[ordered[-1],k]-f[ordered[0],k]
            if span==0: continue
            dist[ordered[[0,-1]]]=np.inf
            dist[ordered[1:-1]]+=(f[ordered[2:],k]-f[ordered[:-2],k])/span
    return dist


