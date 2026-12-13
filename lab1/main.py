import sys, argparse
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import *
from continuous import run, objective


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--seed',type=int,default=0); args=parser.parse_args()
    out=Path(__file__).parent/'results'; out.mkdir(exist_ok=True)
    groups={}; histories={}; rows=[]
    for label,method,sigma in [('GA 0.04','GA',.04),('GA 0.001','GA',.001),('Random','random',.04)]:
        groups[label]=[]; histories[label]=[]
        for seed in range(args.seed,args.seed+20):
            v,x,h=run(seed,method,'cigar',9,-100,100,generations=200,sigma=sigma)
            groups[label].append(v); histories[label].append(h); rows.append([label,seed,8040,v,*x])
    save_csv(out/'runs.csv',['method','seed','evaluations','best']+[f'x{i+1}' for i in range(9)],rows)
    save_csv(out/'history.csv',['method','seed','generation','evaluations','best'],[[m,args.seed+i,g,40*(g+1),v] for m,hs in histories.items() for i,h in enumerate(hs) for g,v in enumerate(h)])
    curves(out/'convergence.png',histories,40,log=True)
    diagram(out/'algorithm.png',['Инициализация 40 особей','Оценка f → турнирный отбор','Арифметический кроссовер → мутация','Ограничение координат → элитизм','200 поколений → лучший вектор'])
    print(table(groups))

if __name__=='__main__': main()
