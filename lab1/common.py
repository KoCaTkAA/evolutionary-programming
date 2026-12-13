import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def save_csv(path, header, rows):
    with open(path, 'w', encoding='utf-8-sig', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


def stats(values):
    a = np.asarray(values, dtype=float)
    return [a.min(), a.mean(), np.median(a), a.std(ddof=1), a.max()]


def table(groups):
    lines = ['| Метод | Мин. | Среднее | Медиана | Ст. откл. | Макс. |',
             '|---|---:|---:|---:|---:|---:|---:|']
    for name, values in groups.items():
        lines.append('| ' + name + ' | ' + ' | '.join(f'{x:.6g}' for x in stats(values)) + ' |')
    return '\n'.join(lines)


def curves(path, histories, step, ylabel='Лучшее значение f', log=False):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for name, series in histories.items():
        a = np.asarray(series)
        x = np.arange(1, a.shape[1]+1)*step
        if log:
            a = np.maximum(a, 1e-16)
        ax.plot(x, a.mean(axis=0), label=name)
        ax.fill_between(x, a.min(axis=0), a.max(axis=0), alpha=.12)
    if log:
        ax.set_yscale('log')
    ax.set(xlabel='Число оценок функции', ylabel=ylabel)
    ax.grid(alpha=.25); ax.legend(); fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def diagram(path, steps):
    fig, ax = plt.subplots(figsize=(8, 1.2*len(steps)))
    ax.set_xlim(0, 1); ax.set_ylim(0, len(steps)); ax.axis('off')
    for i, s in enumerate(steps):
        y = len(steps)-i-.5
        ax.text(.5,y,s,ha='center',va='center',fontsize=11,bbox=dict(boxstyle='round,pad=.5',fc='#e9f1fb',ec='#5277a3'))
        if i<len(steps)-1: ax.annotate('',xy=(.5,y-.73),xytext=(.5,y-.26),arrowprops=dict(arrowstyle='->'))
    fig.tight_layout(); fig.savefig(path,dpi=130); plt.close(fig)
