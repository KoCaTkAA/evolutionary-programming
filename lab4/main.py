import sys, argparse
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import *
from set_cover import Problem, generate, solve

N=48; B=64; SIZE=32; GEN=40; DATA_SEED=26016
MATRIX,COST=generate(N,B,DATA_SEED)
DEFAULT=Problem(MATRIX,COST)
FULL=DEFAULT.full; MASKS=DEFAULT.masks; PENALTY=DEFAULT.penalty


def coverage(x):
    return DEFAULT.coverage(x)


def evaluate(p):
    return DEFAULT.evaluate(p)


def repair(x,rng,randomized=False):
    return DEFAULT.repair(x,rng,randomized)


def run(seed,method):
    return solve(DEFAULT,seed,method,SIZE,GEN)


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--seed',type=int,default=0); args=parser.parse_args()
    out=Path(__file__).parent/'results'; out.mkdir(exist_ok=True)
    save_csv(out/'tests.csv',['test','time_ms']+[f'branch_{i+1}' for i in range(B)],[[i+1,COST[i],*MATRIX[i]] for i in range(N)])
    methods=['GA penalty','GA repair','random greedy']; rows=[]; histories={}; groups={}; best=None
    for m in methods:
        histories[m]=[]; groups[m]=[]
        for seed in range(args.seed,args.seed+30):
            x,c,b,h,frac,t=run(seed,m); rows.append([m,seed,SIZE*(GEN+1),c,b,c+PENALTY*b,int(x.sum()),frac,t,''.join(str(int(v)) for v in x)]); histories[m].append(h); groups[m].append(c+PENALTY*b)
            if best is None or (b,c)<(best[0],best[1]): best=(b,c,x,m,seed)
    save_csv(out/'runs.csv',['method','seed','evaluations','time_ms','missing','fitness','test_count','mean_feasible_fraction','runtime_s','mask'],rows)
    save_csv(out/'history.csv',['method','seed','generation','evaluations','best_fitness'],[[m,args.seed+i,g,(g+1)*SIZE,v] for m,hs in histories.items() for i,h in enumerate(hs) for g,v in enumerate(h)])
    save_csv(out/'best_suite.csv',['test','time_ms','covered_branches'],[[i+1,COST[i],' '.join(map(str,np.flatnonzero(MATRIX[i])+1))] for i in np.flatnonzero(best[2])]); curves(out/'convergence.png',histories,SIZE,ylabel='Лучший штрафной фитнес')
    diagram(out/'algorithm.png',['Бинарная маска → покрытие ветвей','Отбор → равномерный кроссовер','Битовая мутация → ремонт (вариант)','Элитизм → повтор до лимита','Набор тестов и покрытие'])
    fig,ax=plt.subplots(figsize=(7,4.5)); ax.boxplot([groups[m] for m in methods]); ax.set_xticks(np.arange(1,len(methods)+1),methods); ax.set_ylabel('Итоговый штрафной фитнес'); ax.grid(axis='y',alpha=.2); fig.tight_layout(); fig.savefig(out/'boxplot.png',dpi=150); plt.close(fig)
    fig,ax=plt.subplots(figsize=(10,4)); chosen=np.flatnonzero(best[2]); ax.imshow(MATRIX[chosen],aspect='auto',cmap='Blues',interpolation='nearest'); ax.set(xlabel='Ветвь (номер − 1)',ylabel='Номер теста',yticks=np.arange(len(chosen)),yticklabels=chosen+1); fig.tight_layout(); fig.savefig(out/'coverage.png',dpi=150); plt.close(fig)
    print(table(groups)); print(best[:2],best[3:])

if __name__=='__main__': main()
