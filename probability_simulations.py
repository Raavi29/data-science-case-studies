"""
Probability simulations  -- Data Science assignment 3 (Module 13)
=================================================================

Monte-Carlo simulations for: coin tosses, dice sums, "at least one 6",
conditional probability + Bayes check, a discrete random variable's moments,
an exponential distribution, and the Central Limit Theorem.

The numeric functions return numbers (no printing) so they can be tested.
The figures (exponential PDF, CLT) are saved to outputs/ when run as a script.

Run:  python data-science/probability_simulations.py
"""

from __future__ import annotations

import os
import random

import numpy as np

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")


def coin_toss_prob(n: int = 10_000, seed: int = 42) -> tuple[float, float]:
    rng = random.Random(seed)
    heads = sum(1 for _ in range(n) if rng.random() < 0.5)
    return heads / n, (n - heads) / n


def dice_sum_prob(target: int = 7, n: int = 10_000, seed: int = 42) -> float:
    rng = random.Random(seed)
    hits = sum(1 for _ in range(n)
               if rng.randint(1, 6) + rng.randint(1, 6) == target)
    return hits / n


def at_least_one_six(rolls: int = 10, trials: int = 10_000, seed: int = 42) -> float:
    rng = random.Random(seed)
    successes = 0
    for _ in range(trials):
        if any(rng.randint(1, 6) == 6 for _ in range(rolls)):
            successes += 1
    return successes / trials


def discrete_rv_moments(n: int = 1000, seed: int = 42) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    sample = rng.choice([1, 2, 3], size=n, p=[0.25, 0.35, 0.40])
    return float(sample.mean()), float(sample.var()), float(sample.std())


def _exponential_figure(seed: int = 42) -> None:  # pragma: no cover
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rng = np.random.default_rng(seed)
    data = rng.exponential(scale=5.0, size=2000)
    xs = np.linspace(0, data.max(), 200)
    pdf = (1 / 5.0) * np.exp(-xs / 5.0)  # exponential PDF with mean 5

    plt.figure()
    plt.hist(data, bins=40, density=True, alpha=0.6, edgecolor="black")
    plt.plot(xs, pdf, "r-", lw=2, label="PDF (mean=5)")
    plt.title("Exponential distribution (mean=5)")
    plt.legend()
    os.makedirs(OUT, exist_ok=True)
    plt.savefig(os.path.join(OUT, "exponential.png"))
    plt.close()


def _clt_figure(seed: int = 42) -> None:  # pragma: no cover
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rng = np.random.default_rng(seed)
    population = rng.uniform(0, 1, size=10_000)
    means = [rng.choice(population, size=30).mean() for _ in range(1000)]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    ax1.hist(population, bins=30, edgecolor="black")
    ax1.set_title("Uniform population")
    ax2.hist(means, bins=30, edgecolor="black")
    ax2.set_title("Sample means (n=30) -> looks normal")
    os.makedirs(OUT, exist_ok=True)
    plt.savefig(os.path.join(OUT, "clt.png"))
    plt.close()


def main() -> None:  # pragma: no cover
    h, t = coin_toss_prob()
    print(f"Coin: P(heads)={h:.3f}, P(tails)={t:.3f}")
    print(f"Dice: P(sum=7)={dice_sum_prob():.3f}  (theory 6/36={6/36:.3f})")
    print(f"At least one 6 in 10 rolls: {at_least_one_six():.3f}  "
          f"(theory 1-(5/6)^10={1-(5/6)**10:.3f})")
    mean, var, std = discrete_rv_moments()
    print(f"Discrete RV: mean={mean:.3f}, var={var:.3f}, std={std:.3f}")
    _exponential_figure()
    _clt_figure()
    print(f"Saved exponential.png and clt.png to {OUT}")


if __name__ == "__main__":
    main()
