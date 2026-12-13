import numpy as np


def objective(x, name):
    if name == 'cigar':
        return x[...,0]**2 + 1e6*np.sum(x[...,1:]**2, axis=-1)
    if name == 'powers':
        return np.sum(np.abs(x)**np.linspace(2, 6, x.shape[-1]), axis=-1)
    if name == 'rastrigin':
        return np.sum(x*x - 10*np.cos(2*np.pi*x)+10, axis=-1)
    if name == 'rosenbrock':
        return np.sum(100*(x[...,1:]-x[...,:-1]**2)**2+(1-x[...,:-1])**2, axis=-1)
    if name == 'ackley':
        return -20*np.exp(-.2*np.sqrt(np.mean(x*x,axis=-1)))-np.exp(np.mean(np.cos(2*np.pi*x),axis=-1))+20+np.e
    raise ValueError(name)


def run(seed, method, name, d, lo, hi, size=40, generations=100, sigma=.04, pm=None):
    rng=np.random.default_rng(seed)
    if pm is None: pm=1/d
    pop=rng.uniform(lo,hi,(size,d)); fit=objective(pop,name)
    best=pop[fit.argmin()].copy(); value=float(fit.min()); history=[value]
    for _ in range(generations):
        if method=='random':
            child=rng.uniform(lo,hi,(size,d))
        elif method=='GA':
            candidates=rng.integers(size,size=(size,2,3))
            parents=candidates[np.arange(size)[:,None],np.arange(2)[None,:],fit[candidates].argmin(axis=2)]
            a,b=pop[parents[:,0]],pop[parents[:,1]]
            w=rng.uniform(0,1,(size,d))
            child=np.where(rng.random((size,1))<.9,w*a+(1-w)*b,a)
            child+=rng.normal(0,sigma*(hi-lo),(size,d))*(rng.random((size,d))<pm)
        elif method=='ES':
            # (mu+lambda) selection: each parent creates one Gaussian offspring.
            child=pop+rng.normal(0,sigma*(hi-lo),(size,d))
        elif method=='DE':
            child=np.empty_like(pop)
            for i in range(size):
                a,b,c=rng.choice(np.delete(np.arange(size),i),3,replace=False)
                mutant=pop[a]+.6*(pop[b]-pop[c])
                mask=rng.random(d)<.9; mask[rng.integers(d)]=True
                child[i]=np.where(mask,mutant,pop[i])
        else: raise ValueError(method)
        child=np.clip(child,lo,hi); scores=objective(child,name)
        if scores.min()<value:
            value=float(scores.min()); best=child[scores.argmin()].copy()
        if method=='GA':
            # Elitism: replace worst child by best parent (cached evaluation).
            j=scores.argmax(); k=fit.argmin()
            if fit[k]<scores[j]: child[j]=pop[k]; scores[j]=fit[k]
            pop,fit=child,scores
        elif method=='ES':
            combined=np.concatenate([pop,child]); scores=np.concatenate([fit,scores])
            ids=np.argsort(scores)[:size]; pop,fit=combined[ids],scores[ids]
        elif method=='DE':
            mask=scores<=fit; pop[mask]=child[mask]; fit[mask]=scores[mask]
        else: pop,fit=child,scores
        history.append(value)
    return value,best,history
