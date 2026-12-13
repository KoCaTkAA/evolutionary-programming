import sys, argparse
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import *
from pareto import ranks, crowding, igd_plus
P=4; T=4; D=P*T; SIZE=32; GEN=45; DATA_SEED=26016; SCENARIOS=12
rng=np.random.default_rng(DATA_SEED)
BASE=np.array([20,28,16,24]); VOLUME=np.array([2,1,3,2]); LIMIT=np.tile(BASE*2,(T,1))
PRICE=rng.integers(8,19,size=(T,P)); DEMAND=np.maximum(0,np.rint(rng.normal(BASE,BASE*.25,size=(SCENARIOS,T,P)))).astype(int)
SCALE=np.array([(LIMIT*PRICE).sum(),1,(LIMIT*VOLUME).sum()])

def evaluate(p):
    p=np.atleast_2d(p).reshape(-1,T,P); stock=np.zeros((len(p),SCENARIOS,P)); shortage=np.zeros(len(p)); storage=np.zeros(len(p))
    for t in range(T):
        net=stock+p[:,None,t,:]-DEMAND[None,:,t,:]
        shortage+=np.maximum(-net,0).sum(axis=(1,2)); stock=np.maximum(net,0)
        storage+=(stock*VOLUME).sum(axis=(1,2))
    return np.column_stack([(p*PRICE).sum(axis=(1,2)),shortage/DEMAND.sum(),storage/(T*SCENARIOS)])

def run(seed, weight=None):
    rng=np.random.default_rng(seed); lim=LIMIT.ravel(); pop=rng.integers(0,lim+1,size=(SIZE,D)); f=evaluate(pop); hist=[]
    def ordering(f):
        if weight is None:
            r=ranks(f); return r,-crowding(f,r)
        return (f/SCALE)@weight,np.zeros(len(f))
    for g in range(GEN+1):
        hist.append([*f.min(axis=0),len(np.unique(f[ranks(f)==0],axis=0))])
        if g==GEN: break
        a,b=ordering(f); cand=rng.integers(SIZE,size=(SIZE,2,2)); left,right=cand[:,:,0],cand[:,:,1]
        win=np.where((a[left]<a[right])|((a[left]==a[right])&(b[left]<=b[right])),left,right)
        p,q=pop[win[:,0]],pop[win[:,1]]
        ch=np.where(rng.random((SIZE,1))<.9,np.where(rng.random((SIZE,D))<.5,p,q),p)
        ch=np.clip(ch+rng.integers(-8,9,size=(SIZE,D))*(rng.random((SIZE,D))<1/D),0,lim)
        cf=evaluate(ch); pop=np.concatenate([pop,ch]); f=np.concatenate([f,cf]); a,b=ordering(f); ids=np.lexsort((b,a))[:SIZE]; pop,f=pop[ids],f[ids]
    uf,idx=np.unique(f,axis=0,return_index=True)
    ids=idx[ranks(uf)==0] if weight is None else np.array([((f/SCALE)@weight).argmin()])
    return pop[ids],f[ids],hist

def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--seed',type=int,default=0); args=parser.parse_args()
    out=Path(__file__).parent/'results'; out.mkdir(exist_ok=True)
    save_csv(out/'products.csv',['month','product','price','unit_volume','max_order'],[[t+1,i+1,PRICE[t,i],VOLUME[i],LIMIT[t,i]] for t in range(T) for i in range(P)])
    save_csv(out/'demand.csv',['scenario','month','product','demand'],[[s+1,t+1,i+1,DEMAND[s,t,i]] for s in range(SCENARIOS) for t in range(T) for i in range(P)])
    methods=[('NSGA-II',None),('cost',np.array([.7,.2,.1])),('shortage',np.array([.1,.8,.1])),('balanced',np.array([.33,.34,.33]))]; rows=[]; runs=[]; hist=[]; fronts={}; groups={}; per_run={}
    for name,w in methods:
        fronts[name]=[]; groups[name]=[]
        for seed in range(args.seed,args.seed+20):
            p,f,h=run(seed,w); fronts[name].extend(zip(p,f)); groups[name].append(float(f[:,1].min()))
            per_run[name,seed]=f
            for x,ff in zip(p,f): rows.append([name,seed,*ff,*x])
            runs.append([name,seed,SIZE*(GEN+1),*f.min(axis=0),len(f)])
            hist.extend([[name,seed,g,*v] for g,v in enumerate(h)])
    genes=[f'q{t+1}_{i+1}' for t in range(T) for i in range(P)]
    save_csv(out/'fronts.csv',['method','seed','cost','shortage_rate','storage']+genes,rows)
    save_csv(out/'runs.csv',['method','seed','evaluations','min_cost','min_shortage','min_storage','front_size'],runs)
    save_csv(out/'history.csv',['method','seed','generation','min_cost','min_shortage','min_storage','front_size'],hist)
    all_f=np.unique(np.concatenate(list(per_run.values())),axis=0)
    reference=all_f[ranks(all_f)==0]
    save_csv(out/'reference_front.csv',['cost','shortage_rate','storage'],reference)
    quality_rows=[]
    for (m,seed),ff in per_run.items():
        score=igd_plus(ff,reference,SCALE)
        fraction=float(np.mean(np.any(np.all(np.isclose(reference[:,None,:],ff[None,:,:],rtol=0,atol=1e-10),axis=2),axis=1)))
        quality_rows.append([m,seed,SIZE*(GEN+1),len(ff),score,fraction])
    save_csv(out/'quality.csv',['method','seed','evaluations','front_size','igd_plus','reference_fraction'],quality_rows)
    a=fronts['NSGA-II']; f=np.array([v[1] for v in a]); uf,idx=np.unique(f,axis=0,return_index=True); idx=idx[ranks(uf)==0]; front=[a[i] for i in idx]; f=np.array([x[1] for x in front]); lo=f.min(axis=0); hi=f.max(axis=0); norm=(f-lo)/np.maximum(hi-lo,1e-12)
    chosen=[f[:,0].argmin(),f[:,1].argmin()]; chosen.append(next(i for i in np.argsort(np.linalg.norm(norm,axis=1)) if i not in chosen))
    labels=['Дешёвый','Минимум дефицита','Компромисс']; reps=[front[i] for i in chosen]
    save_csv(out/'representatives.csv',['plan','cost','shortage_rate','storage']+genes,[[l,*ff,*x] for l,(x,ff) in zip(labels,reps)])
    for i,j,n in [(0,1,'cost_shortage'),(0,2,'cost_storage'),(1,2,'shortage_storage')]:
        fig,ax=plt.subplots(figsize=(7,5)); names=['Затраты, усл. ед.','Доля неудовлетворённого спроса','Средний объём хранения']
        for m,_ in methods:
            values=np.array([v[1] for v in fronts[m]]); ax.scatter(values[:,i],values[:,j],alpha=.3,s=12,label=m)
        ax.scatter(reference[:,i],reference[:,j],s=15,c='black',label='Общий эмпирический фронт'); ax.set(xlabel=names[i],ylabel=names[j]); ax.grid(alpha=.2); ax.legend(); fig.tight_layout(); fig.savefig(out/(n+'.png'),dpi=150); plt.close(fig)
    diagram(out/'algorithm.png',['Целочисленная популяция → три цели','Ранги Парето → crowding distance','Турнир → кроссовер → мутация','Объединение родителей и потомков','Элитный отбор → фронт Парето'])
    desc='\n'.join(f'| {label} | {ff[0]:.0f} | {ff[1]:.3%} | {ff[2]:.2f} |' for label,(x,ff) in zip(labels,reps))
    print(table(groups)); print(desc)

if __name__=='__main__': main()
