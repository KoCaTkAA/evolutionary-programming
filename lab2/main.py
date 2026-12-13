import sys, argparse
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import *
N=24; K=8; SIZE=40; GEN=60; DATA_SEED=26016

def make_graph():
    rng=np.random.default_rng(DATA_SEED)
    edges={(i,j) for i in range(N) for j in range(i+1,N) if i%4!=j%4 and rng.random()<.42}
    edges.update((i,j) for i in range(4) for j in range(i+1,4))
    return np.array(sorted(edges))
EDGES=make_graph(); A,B=EDGES.T
ADJ=[np.concatenate((B[A==i],A[B==i])) for i in range(N)]

def evaluate(p):
    p=np.atleast_2d(p)
    return np.stack([(p==c).any(axis=1) for c in range(K)],axis=1).sum(axis=1),(p[:,A]==p[:,B]).sum(axis=1)

def repair(x,rng):
    x=x.copy()
    for i in rng.permutation(N):
        if np.any(x[ADJ[i]]==x[i]):
            counts=np.bincount(x[ADJ[i]],minlength=K)
            score=counts*2+(np.bincount(x,minlength=K)==0)
            x[i]=rng.choice(np.flatnonzero(score==score.min()))
    return x

def canonical(x):
    mapping={}; return np.array([mapping.setdefault(int(c),len(mapping)) for c in x])

def greedy(rng):
    x=np.full(N,-1)
    for i in rng.permutation(N):
        used=set(x[ADJ[i]]); free=[c for c in range(K) if c not in used]
        x[i]=free[0] if free else rng.integers(K)
    return x

def run(seed, method):
    rng=np.random.default_rng(seed)
    def new():
        if method=='random greedy': return np.array([greedy(rng) for _ in range(SIZE)])
        return rng.integers(K,size=(SIZE,N))
    pop=new(); best=None; best_score=float('inf'); hist=[]; feasible=[]
    for g in range(GEN+1):
        if method.startswith('repair'): pop=np.array([repair(x,rng) for x in pop])
        pop=np.array([canonical(x) for x in pop]); colors,conf=evaluate(pop); fit=colors+(K+1)*conf
        i=fit.argmin()
        if fit[i]<best_score: best_score=float(fit[i]); best=pop[i].copy()
        hist.append(best_score); feasible.append(float(np.mean(conf==0)))
        if g==GEN: break
        if method=='random greedy': pop=new(); continue
        ids=rng.integers(SIZE,size=(SIZE,2,3)); win=np.take_along_axis(ids,fit[ids].argmin(axis=2)[...,None],axis=2)[...,0]
        a,b=pop[win[:,0]],pop[win[:,1]]
        mask=np.arange(N)[None,:]<rng.integers(1,N,size=(SIZE,1)) if method=='repair one-point' else rng.random((SIZE,N))<.5
        child=np.where(rng.random((SIZE,1))<.9,np.where(mask,a,b),a)
        child=np.where(rng.random((SIZE,N))<1/N,rng.integers(K,size=(SIZE,N)),child)
        child[0]=best; pop=child
    c,bad=evaluate(best); return best,int(c[0]),int(bad[0]),hist,feasible

def main():
    p=argparse.ArgumentParser(); p.add_argument('--seed',type=int,default=0); args=p.parse_args()
    out=Path(__file__).parent/'results'; out.mkdir(exist_ok=True)
    save_csv(out/'edges.csv',['u','v'],EDGES+1)
    methods=['penalty uniform','repair uniform','repair one-point','random greedy']; rows=[]; histories={}; groups={}; best=None; examples=[]
    for label,x in [('valid planted',np.arange(N)%4),('valid five colors',np.r_[4,np.arange(1,N)%4]),('invalid all same',np.zeros(N,int)),('invalid two colors',np.arange(N)%2)]:
        c,b=evaluate(x); examples.append([label,int(c[0]),int(b[0]),' '.join(map(str,x+1))])
    save_csv(out/'examples.csv',['example','colors','conflicts','assignment_1based'],examples)
    for method in methods:
        histories[method]=[]; groups[method]=[]
        for seed in range(args.seed,args.seed+20):
            x,c,b,h,feas=run(seed,method); rows.append([method,seed,SIZE*(GEN+1),c,b,c+(K+1)*b,np.mean(feas),' '.join(map(str,x+1))]); histories[method].append(h); groups[method].append(c+(K+1)*b)
            if method!='random greedy' and (best is None or (b,c)<(best[0],best[1])): best=(b,c,x)
    save_csv(out/'runs.csv',['method','seed','evaluations','colors','conflicts','fitness','mean_population_feasible','assignment_1based'],rows)
    save_csv(out/'history.csv',['method','seed','generation','evaluations','best_fitness'],[[m,args.seed+i,g,(g+1)*SIZE,v] for m,hs in histories.items() for i,h in enumerate(hs) for g,v in enumerate(h)])
    save_csv(out/'best_assignment.csv',['vertex','color'],[[i+1,c+1] for i,c in enumerate(best[2])]); curves(out/'convergence.png',histories,SIZE,ylabel='Лучший штрафной фитнес')
    diagram(out/'algorithm.png',['Вектор цветов → оценка конфликтов','Турнир из трёх → кроссовер','Мутация цвета → ремонт (опционально)','Элитизм → новое поколение','Лучшее решение'])
    fig,ax=plt.subplots(figsize=(7,7)); theta=np.arange(N)*2*np.pi/N; xy=np.column_stack([np.cos(theta),np.sin(theta)])
    for i,j in EDGES: ax.plot(xy[[i,j],0],xy[[i,j],1],color='.75',lw=.6,zorder=1)
    ax.scatter(*xy.T,c=best[2],cmap='tab10',vmin=0,vmax=9,s=360,zorder=2)
    for i,(x,y) in enumerate(xy): ax.text(x,y,str(i+1),ha='center',va='center',fontsize=8,zorder=3)
    ax.axis('off'); ax.set_aspect('equal'); ax.set_title(f'Цветов: {best[1]}, конфликтов: {best[0]}'); fig.tight_layout(); fig.savefig(out/'coloring.png',dpi=150); plt.close(fig)
    print(table(groups))

if __name__=='__main__': main()
