"""Compare black-box optimisers for the pre-filter coder at an equal evaluation budget.

Every method gets the same number of objective evaluations (BUDGET) and is repeated with SEEDS random seeds.
Filters are optimised on the training speakers and then scored once on held-out speakers.
Writes results/results.json.
"""
import json
import os
import random
import time
import warnings
from multiprocessing import Pool

import numpy as np
import optuna
from deap import base, creator, tools
from scipy.optimize import minimize

from coder import K_MAX, load, reflection_to_fir, code, pesq_wb, snr_db

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)

DATA = os.environ.get("SPEECH_DIR", "MS-SNSD/clean_train")
TRAIN = [f"{s}_{n:03d}.wav" for s in ["p234", "p247", "p263", "p283"] for n in (2, 3)]
TEST = [f"{s}_{n:03d}.wav" for s in ["p360", "p347", "p334", "p314"] for n in (30, 31, 32)]
BITS = 6
ORDER = 4
BUDGET = int(os.environ.get("BUDGET", 100))
SEEDS = list(range(int(os.environ.get("N_SEEDS", 5))))

_signals = None


def _init(paths):
    global _signals
    _signals = [load(p) for p in paths]


def _one(args):
    i, b = args
    x = _signals[i]
    x_hat = code(x, b, BITS)
    return pesq_wb(x, x_hat), snr_db(x, x_hat)


class Objective:
    """Mean training PESQ for reflection coefficients k. Counts calls and stops at the budget."""

    def __init__(self, pool, n_files):
        self.pool, self.n, self.calls, self.best, self.best_k, self.curve = pool, n_files, 0, -np.inf, None, []

    def score(self, k):
        b = reflection_to_fir(np.clip(k, -K_MAX, K_MAX))
        out = self.pool.map(_one, [(i, b) for i in range(self.n)])
        return float(np.mean([o[0] for o in out])), float(np.mean([o[1] for o in out]))

    def __call__(self, k):
        if self.calls >= BUDGET:
            raise StopIteration
        self.calls += 1
        p, _ = self.score(k)
        if p > self.best:
            self.best, self.best_k = p, np.clip(np.asarray(k, float), -K_MAX, K_MAX)
        self.curve.append(self.best)
        return p


def random_search(obj, rng):
    try:
        while True:
            obj(rng.uniform(-K_MAX, K_MAX, ORDER))
    except StopIteration:
        pass


def bayesian(obj, seed):
    sampler = optuna.samplers.TPESampler(seed=seed)
    study = optuna.create_study(direction="maximize", sampler=sampler)

    def f(trial):
        return obj([trial.suggest_float(f"k{i}", -K_MAX, K_MAX) for i in range(ORDER)])

    try:
        study.optimize(f, n_trials=BUDGET)
    except StopIteration:
        pass


def gradient(obj, rng):
    """L-BFGS-B with finite-difference gradients (step 0.02, wider than PESQ's own jitter)."""
    try:
        minimize(lambda k: -obj(k), rng.uniform(-K_MAX, K_MAX, ORDER), method="L-BFGS-B",
                 bounds=[(-K_MAX, K_MAX)] * ORDER, options={"maxfun": BUDGET, "eps": 0.02})
        # L-BFGS-B can stop early; spend the rest of the budget on restarts so every method uses the same number
        while True:
            minimize(lambda k: -obj(k), rng.uniform(-K_MAX, K_MAX, ORDER), method="L-BFGS-B",
                     bounds=[(-K_MAX, K_MAX)] * ORDER, options={"maxfun": BUDGET, "eps": 0.02})
    except StopIteration:
        pass


if not hasattr(creator, "FitnessMax"):
    creator.create("FitnessMax", base.Fitness, weights=(1.0,))
    creator.create("Individual", list, fitness=creator.FitnessMax)


def genetic(obj, rng, pop_size=10):
    tb = base.Toolbox()
    tb.register("mate", tools.cxBlend, alpha=0.5)
    tb.register("mutate", tools.mutGaussian, mu=0, sigma=0.15, indpb=0.5)
    tb.register("select", tools.selTournament, tournsize=3)
    pop = [creator.Individual(rng.uniform(-K_MAX, K_MAX, ORDER).tolist()) for _ in range(pop_size)]
    try:
        for ind in pop:
            ind.fitness.values = (obj(ind),)
        while True:
            off = [tb.clone(i) for i in tb.select(pop, len(pop))]
            for a, b in zip(off[::2], off[1::2]):
                if rng.random() < 0.6:
                    tb.mate(a, b)
                    del a.fitness.values, b.fitness.values
            for ind in off:
                if rng.random() < 0.3:
                    tb.mutate(ind)
                    del ind.fitness.values
            for ind in off:
                ind[:] = np.clip(ind, -K_MAX, K_MAX).tolist()
                if not ind.fitness.valid:
                    ind.fitness.values = (obj(ind),)
            best = tools.selBest(pop, 1)[0]
            pop = tools.selBest(off, len(off) - 1) + [tb.clone(best)]  # keep the best one (elitism)
    except StopIteration:
        pass


METHODS = {
    "Random search": lambda o, s: random_search(o, np.random.default_rng(s)),
    "Gradient (L-BFGS-B, finite differences)": lambda o, s: gradient(o, np.random.default_rng(s)),
    "Bayesian optimisation (TPE)": lambda o, s: bayesian(o, s),
    "Genetic algorithm": lambda o, s: (random.seed(s), genetic(o, np.random.default_rng(s))),
}

def main():
    train = [os.path.join(DATA, f) for f in TRAIN]
    test = [os.path.join(DATA, f) for f in TEST]
    results = {"bits": BITS, "order": ORDER, "budget": BUDGET, "seeds": SEEDS,
               "train_files": TRAIN, "test_files": TEST, "fixed": {}, "methods": {}}
    with Pool(2, _init, (train,)) as ptrain, Pool(2, _init, (test,)) as ptest:
        def fir_scores(b):
            o_tr = ptrain.map(_one, [(i, b) for i in range(len(train))])
            o_te = ptest.map(_one, [(i, b) for i in range(len(test))])
            m = lambda o, j: float(np.mean([x[j] for x in o]))
            return {"fir": list(map(float, b)), "train_pesq": m(o_tr, 0), "test_pesq": m(o_te, 0),
                    "test_snr": m(o_te, 1)}

        results["fixed"]["No pre-filter (PCM)"] = fir_scores(np.array([1.0]))
        results["fixed"]["Original fixed filter [0.5, -0.3, 0.2]"] = fir_scores(np.array([1.0, -0.6, 0.4]))
        results["fixed"]["Pre-emphasis 1 - 0.7 z^-1"] = fir_scores(np.array([1.0, -0.7]))
        for name, r in results["fixed"].items():
            print(f"{name:42s} train PESQ {r['train_pesq']:.3f}  test PESQ {r['test_pesq']:.3f}  "
                  f"test SNR {r['test_snr']:.1f}", flush=True)

        for name, run in METHODS.items():
            runs = []
            for s in SEEDS:
                t = time.time()
                obj = Objective(ptrain, len(train))
                run(obj, s)
                b = reflection_to_fir(obj.best_k)
                r = fir_scores(b)
                r.update({"seed": s, "k": list(map(float, obj.best_k)), "calls": obj.calls, "curve": obj.curve,
                          "seconds": round(time.time() - t, 1)})
                runs.append(r)
                print(f"{name:42s} seed {s}  calls {obj.calls}  train PESQ {r['train_pesq']:.3f}  "
                      f"test PESQ {r['test_pesq']:.3f}  test SNR {r['test_snr']:.1f}  ({r['seconds']} s)", flush=True)
            results["methods"][name] = runs
            os.makedirs("results", exist_ok=True)
            json.dump(results, open("results/results.json", "w"), indent=1)


if __name__ == "__main__":
    main()
