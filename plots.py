"""Diagnostic plots saved to reports/."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve

from .uplift import qini_curve


def plot_roc(y, probs: dict, path):
    plt.figure(figsize=(5, 4))
    for name, p in probs.items():
        fpr, tpr, _ = roc_curve(y, p)
        plt.plot(fpr, tpr, label=name)
    plt.plot([0, 1], [0, 1], "k--", lw=0.8)
    plt.xlabel("False positive rate"); plt.ylabel("True positive rate")
    plt.title("Repurchase propensity ROC"); plt.legend(); plt.tight_layout()
    plt.savefig(path, dpi=150); plt.close()


def plot_qini(y, t, score, path):
    frac, q = qini_curve(y, t, score)
    plt.figure(figsize=(5, 4))
    plt.plot(frac, q, label="Uplift model (T-learner)")
    plt.plot(frac, q[-1] * frac, "k--", label="Random targeting")
    plt.xlabel("Fraction of customers contacted"); plt.ylabel("Incremental repurchases")
    plt.title("Qini curve"); plt.legend(); plt.tight_layout()
    plt.savefig(path, dpi=150); plt.close()


def plot_deciles(table, path):
    plt.figure(figsize=(6, 4))
    plt.bar(table["decile"], table["observed_uplift"] * 100, color="#2b7bba")
    plt.axhline(0, color="k", lw=0.8)
    plt.xlabel("Uplift decile (1 = highest predicted uplift)")
    plt.ylabel("Observed uplift (pp)")
    plt.title("Observed uplift by predicted decile"); plt.tight_layout()
    plt.savefig(path, dpi=150); plt.close()
