from dataclasses import dataclass
import time
import numpy as np


def generate(n=48, branches=64, seed=26016, density=None):
    rng = np.random.default_rng(seed)
    matrix = np.zeros((n, branches), dtype=int)
    if density is None:
        for i in range(n):
            matrix[i, rng.choice(branches, size=rng.integers(5, 13), replace=False)] = 1
    else:
        matrix = (rng.random((n, branches)) < density).astype(int)
    for j in np.flatnonzero(matrix.sum(axis=0) == 0):
        matrix[rng.integers(n), j] = 1
    return matrix, rng.integers(2, 31, size=n)


@dataclass
class Problem:
    matrix: np.ndarray
    cost: np.ndarray

    def __post_init__(self):
        self.matrix = np.asarray(self.matrix)
        self.cost = np.asarray(self.cost)
        if self.matrix.ndim != 2 or self.cost.shape != (self.matrix.shape[0],):
            raise ValueError('Coverage rows must match test costs')
        if not self.matrix.size or np.any((self.matrix != 0) & (self.matrix != 1)) or np.any(self.cost <= 0):
            raise ValueError('Nonempty binary coverage and positive costs are required')
        if np.any(self.matrix.sum(axis=0) == 0):
            raise ValueError('Every branch must be covered by at least one test')
        if np.any(~np.isfinite(self.cost)) or np.any(self.cost != np.floor(self.cost)):
            raise ValueError('Test costs must be finite positive integers')
        self.matrix = self.matrix.astype(int)
        self.cost = self.cost.astype(int)
        self.n, self.branches = self.matrix.shape
        self.full = (1 << self.branches) - 1
        self.masks = [sum(1 << int(j) for j in np.flatnonzero(row)) for row in self.matrix]
        self.penalty = int(self.cost.sum()) + 1

    def coverage(self, x):
        mask = 0
        for i in np.flatnonzero(x):
            mask |= self.masks[i]
        return mask

    def evaluate(self, pop):
        pop = np.atleast_2d(pop)
        missing = self.branches - (pop.astype(int) @ self.matrix > 0).sum(axis=1)
        return pop @ self.cost, missing

    def repair(self, x, rng, randomized=False):
        x = x.copy()
        covered = self.coverage(x)
        noise = rng.uniform(.65, 1.35, self.n) if randomized else np.ones(self.n)
        while covered != self.full:
            missing = self.full ^ covered
            score = [(mask & missing).bit_count() / self.cost[i] * noise[i]
                     if not x[i] else 0 for i, mask in enumerate(self.masks)]
            i = int(np.argmax(score))
            x[i] = True
            covered |= self.masks[i]
        counts = x.astype(int) @ self.matrix
        ids = np.flatnonzero(x)
        ids = ids[np.argsort(-self.cost[ids] * rng.uniform(.9, 1.1, len(ids)))]
        for i in ids:
            if np.all(counts[self.matrix[i] > 0] > 1):
                x[i] = False
                counts -= self.matrix[i]
        return x


def solve(problem, seed, method, size=32, generations=40):
    if method not in ('GA penalty', 'GA repair', 'random greedy'):
        raise ValueError(f'Unknown method: {method}')
    rng = np.random.default_rng(seed)
    start = time.perf_counter()
    best_score = float('inf')
    best = None
    history, fractions = [], []

    def initialize():
        if method == 'random greedy':
            return np.array([problem.repair(np.zeros(problem.n, bool), rng, True) for _ in range(size)])
        return rng.random((size, problem.n)) < .25

    pop = initialize()
    for g in range(generations + 1):
        if method == 'GA repair':
            pop = np.array([problem.repair(x, rng) for x in pop])
        cost, missing = problem.evaluate(pop)
        fit = cost + problem.penalty * missing
        i = fit.argmin()
        if fit[i] < best_score:
            best_score, best = int(fit[i]), pop[i].copy()
        history.append(best_score)
        fractions.append(float(np.mean(missing == 0)))
        if g == generations:
            break
        if method == 'random greedy':
            pop = initialize()
            continue
        ids = rng.integers(size, size=(size, 2, 3))
        winners = np.take_along_axis(ids, fit[ids].argmin(axis=2)[..., None], axis=2)[..., 0]
        a, b = pop[winners[:, 0]], pop[winners[:, 1]]
        children = np.where(rng.random((size, 1)) < .9,
                            np.where(rng.random((size, problem.n)) < .5, a, b), a)
        children ^= rng.random((size, problem.n)) < 1 / problem.n
        children[0] = best
        pop = children
    cost, missing = problem.evaluate(best)
    return best, int(cost[0]), int(missing[0]), history, np.mean(fractions), time.perf_counter() - start
