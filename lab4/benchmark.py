import argparse
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import np, plt, save_csv
from set_cover import Problem, generate, solve

CONFIGS=[('small',32,48,.12),('base',48,64,.12),
         ('large',72,96,.12),('dense',48,64,.25)]
METHODS=['GA penalty','GA repair','random greedy']
SIZE=32
GENERATIONS=40
RUNS=30


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--seed',type=int,default=0)
    args=parser.parse_args()
    out=Path(__file__).parent/'results/benchmark'
    out.mkdir(parents=True,exist_ok=True)
    rows=[]; configs=[]
    fig,axes=plt.subplots(2,2,figsize=(11,8))
    comparisons=[]
    for ax,(name,n,b,density) in zip(axes.ravel(),CONFIGS):
        data_seed=26016
        problem=Problem(*generate(n,b,data_seed,density))
        actual_density=float(problem.matrix.mean())
        configs.append([name,n,b,density,actual_density,data_seed,SIZE,GENERATIONS,RUNS])
        save_csv(out/(name+'_data.csv'),['test','time_ms']+[f'branch_{j+1}' for j in range(b)],
                 [[i+1,problem.cost[i],*problem.matrix[i]] for i in range(n)])
        groups={m:[] for m in METHODS}
        for method in METHODS:
            for seed in range(args.seed,args.seed+RUNS):
                x,c,missing,history,fraction,elapsed=solve(problem,seed,method,SIZE,GENERATIONS)
                fitness=c+problem.penalty*missing
                row=[name,method,seed,SIZE*(GENERATIONS+1),c,missing,fitness,int(x.sum()),elapsed,
                     ''.join(str(int(v)) for v in x)]
                rows.append(row); groups[method].append(fitness)
            print(f'{name}: {method} finished',flush=True)
        # Compare matched search seeds, with fixed data within each instance.
        ga=np.array(groups['GA repair']); greedy=np.array(groups['random greedy'])
        comparisons.append([name,int(np.sum(ga<greedy)),int(np.sum(ga==greedy)),int(np.sum(ga>greedy))])
        ax.boxplot([groups[m] for m in METHODS])
        ax.set_xticks(np.arange(1,len(METHODS)+1),METHODS,fontsize=8)
        ax.set_title(f'{name}: {n} tests, {b} branches, density={actual_density:.3f}')
        ax.set_ylabel('Penalized cost'); ax.grid(axis='y',alpha=.2)
    save_csv(out/'config.csv',['instance','tests','branches','target_density','actual_density','data_seed','population','generations','runs'],configs)
    save_csv(out/'runs.csv',['instance','method','seed','evaluations','time_ms','missing','fitness','test_count','runtime_s','mask'],rows)
    save_csv(out/'paired.csv',['instance','ga_repair_better','equal','greedy_better'],comparisons)
    fig.tight_layout(); fig.savefig(out/'comparison.png',dpi=150); plt.close(fig)


if __name__=='__main__':
    main()
