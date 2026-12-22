"""Measure a few things and grade them against thresholds written up front."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

SEED = 223


def grade(value, limit, higher_is_better=True):
    ok = value >= limit if higher_is_better else value <= limit
    return "pass" if ok else "review"


def run():
    X, y = load_breast_cancer(return_X_y=True)
    Xtr, Xte, ytr, yte = train_test_split(X, y, random_state=SEED, stratify=y)
    m = RandomForestClassifier(200, random_state=SEED).fit(Xtr, ytr)
    acc = m.score(Xte, yte)
    noisy = Xte + np.random.default_rng(SEED).normal(0, 0.1, Xte.shape) * Xtr.std(0)
    checks = [("measure", "test accuracy", acc, 0.95, True),
              ("measure", "flip rate under noise", np.mean(m.predict(noisy) != m.predict(Xte)), 0.02, False),
              ("manage", "train minus test accuracy", m.score(Xtr, ytr) - acc, 0.03, False),
              ("map", "top feature share", m.feature_importances_.max(), 0.3, False),
              ("govern", "rows in test set", float(len(yte)), 500.0, True)]
    table = pd.DataFrame([{"function": f, "check": c, "value": v, "limit": l, "result": grade(v, l, h)}
                          for f, c, v, l, h in checks])
    fig, ax = plt.subplots(figsize=(8, 3.5))
    ax.barh(table.check, 1, color=np.where(table.result == "pass", "#3b8f5a", "#d9531e"))
    for i, r in table.iterrows():
        ax.text(0.02, i, f"{r.value:.3f} (limit {r.limit:g}) {r.result}", va="center", color="white")
    ax.set_xticks([])
    ax.invert_yaxis()
    return table, fig


if __name__ == "__main__":
    from report import save

    save(*run())
