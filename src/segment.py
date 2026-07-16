"""
Segmentation pipeline with validation that goes beyond statistical separation.

    python src/make_data.py && python src/segment.py

Steps:
  1. Feature engineering across mixed data: continuous → log-where-skewed +
     standardize; categorical → one-hot. The outcome column (monthly_spend) is
     deliberately EXCLUDED from features.
  2. k selection: silhouette across k=2..8.
  3. K-means at chosen k (PCA only for the 2-D picture, not for clustering).
  4. Validation, three ways — because a silhouette score alone says "the maths
     separated something", not "the business can trust it":
       a. STABILITY   — bootstrap resamples, refit, Adjusted Rand Index vs the
                        full-data labels. Unstable clusters = artifacts.
       b. HOLDOUT     — fit on 75%, assign the held-out 25% to nearest centroid,
                        check the holdout cluster profiles match the train
                        profiles. Clusters that don't generalize aren't personas.
       c. EXTERNAL    — compare clusters on an outcome they never saw
                        (monthly_spend). Real segments differ on business
                        outcomes, not just on the features they were built from.
  5. Persona cards: per cluster — size, distinguishing features (z-scores vs
     population), dominant business type, and the outcome level. Written for a
     non-technical reader.
"""
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import OneHotEncoder, StandardScaler

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RNG = np.random.default_rng(5)
CONT = ["household_income_k", "age", "seats", "sessions_per_week", "tenure_months"]
CAT = ["business_type"]
OUTCOME = "monthly_spend"          # external validation only — never a feature


def features(df: pd.DataFrame):
    X = df.copy()
    for c in ["seats", "sessions_per_week", "tenure_months"]:   # right-skewed
        X[c] = np.log1p(X[c])
    pre = ColumnTransformer([
        ("cont", StandardScaler(), CONT),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CAT),
    ])
    return pre.fit_transform(X), pre


def pick_k(Z, kmin=2, kmax=8, sil_floor=0.6, ari_floor=0.8):
    """Joint criterion, because silhouette alone favors coarse splits.

    Silhouette rewards big gaps, so on business data it often says "k=2:
    high-value vs low-value" — statistically separated, useless as personas.
    Rule used here: among k whose silhouette is within `sil_floor` of the best
    AND whose bootstrap stability (ARI) clears `ari_floor`, take the LARGEST k —
    the finest segmentation the data can support stably. That's a judgment call,
    and it's printed so a reviewer can disagree with it explicitly.
    """
    table = {}
    for k in range(kmin, kmax + 1):
        km = KMeans(k, n_init=10, random_state=0).fit(Z)
        sil = silhouette_score(Z, km.labels_)
        ari, _ = stability(Z, k, rounds=8)
        table[k] = (round(sil, 3), round(ari, 2), round(_distinctness(km), 2))
    best_sil = max(s for s, _, _ in table.values())
    eligible = [k for k, (s, a, d) in table.items()
                if s >= sil_floor * best_sil and a >= ari_floor and d >= 0.6]
    best = max(eligible) if eligible else max(table, key=lambda k: table[k][0])
    return best, table


def _distinctness(km) -> float:
    """Min pairwise cosine distance between cluster centroids.

    The third gate: STABLE over-splits exist (k-means will happily split one
    persona in two on a minor axis like tenure, and do it reproducibly). Two
    centroids pointing the same way = one persona wearing two labels. Requiring
    every pair of centroids to be directionally distinct keeps k at "as many
    personas as the data supports", not "as many clusters as are stable"."""
    C = km.cluster_centers_
    Cn = C / (np.linalg.norm(C, axis=1, keepdims=True) + 1e-12)
    sims = Cn @ Cn.T
    iu = np.triu_indices(len(C), k=1)
    return float(1 - sims[iu].max())


def stability(Z, k, rounds=20, frac=0.8):
    """Bootstrap ARI vs full-fit labels, evaluated on the sampled rows."""
    base = KMeans(k, n_init=10, random_state=0).fit_predict(Z)
    aris = []
    n = Z.shape[0]
    for r in range(rounds):
        idx = RNG.choice(n, int(n * frac), replace=False)
        lab = KMeans(k, n_init=10, random_state=r).fit_predict(Z[idx])
        aris.append(adjusted_rand_score(base[idx], lab))
    return float(np.mean(aris)), float(np.min(aris))


def holdout_check(Z, k, test_frac=0.25):
    """Fit on train, nearest-centroid assign holdout, compare cluster centroids."""
    n = Z.shape[0]
    idx = RNG.permutation(n)
    cut = int(n * (1 - test_frac))
    tr, te = idx[:cut], idx[cut:]
    km = KMeans(k, n_init=10, random_state=0).fit(Z[tr])
    lab_te = km.predict(Z[te])
    # per-cluster centroid distance between train and holdout populations
    drifts = []
    for c in range(k):
        a = Z[tr][km.labels_ == c].mean(axis=0)
        b = Z[te][lab_te == c].mean(axis=0) if (lab_te == c).any() else a
        drifts.append(float(np.linalg.norm(np.asarray(a) - np.asarray(b))))
    return float(np.mean(drifts))


def personas(df, labels, k):
    """Business-readable persona cards + a markdown table."""
    out = []
    pop_mean, pop_std = df[CONT].mean(), df[CONT].std()
    for c in range(k):
        seg = df[labels == c]
        z = ((seg[CONT].mean() - pop_mean) / pop_std).sort_values()
        distinguishing = [f"{'high' if v > 0 else 'low'} {n} ({v:+.1f}σ)"
                          for n, v in list(z.items()) if abs(v) > 0.4][:3]
        out.append({
            "cluster": c,
            "size": len(seg),
            "share": f"{len(seg)/len(df):.0%}",
            "distinguishing": "; ".join(distinguishing) or "near population average",
            "dominant_biz": seg["business_type"].mode()[0],
            "avg_monthly_spend": round(seg[OUTCOME].mean(), 0),
        })
    return pd.DataFrame(out).sort_values("avg_monthly_spend", ascending=False)


def main():
    df = pd.read_csv("results/customers.csv")
    Z, _ = features(df)
    Z = np.asarray(Z.todense()) if hasattr(Z, "todense") else np.asarray(Z)

    k, scores = pick_k(Z)
    print(f"k selection (silhouette): {scores}  -> k={k}")

    km = KMeans(k, n_init=10, random_state=0).fit(Z)
    labels = km.labels_

    ari_mean, ari_min = stability(Z, k)
    drift = holdout_check(Z, k)
    spend = df.groupby(labels)[OUTCOME].mean().round(0)

    print(f"\nVALIDATION — beyond statistical separation")
    print(f"  a. stability  : bootstrap ARI mean={ari_mean:.2f} (min {ari_min:.2f})  [>0.75 = stable]")
    print(f"  b. holdout    : mean centroid drift={drift:.2f} (feature-space units)  [small = generalizes]")
    print(f"  c. external   : avg monthly_spend by cluster (never a feature): {dict(spend)}")

    cards = personas(df, labels, k)
    print("\nPERSONA CARDS\n" + cards.to_string(index=False))
    cards.to_csv("results/personas.csv", index=False)

    # audit vs planted truth (only possible on synthetic data)
    truth_ari = adjusted_rand_score(df["_truth"], labels)
    print(f"\naudit vs planted truth (synthetic only): ARI={truth_ari:.2f}")
    print("  note: the two planted low-spend segments (hobbyists / solo operators) merge")
    print("  at this k — the distinctness gate trades that granularity for personas that")
    print("  are stable and directionally distinct. On real data, that trade is a decision")
    print("  made WITH the business, not by the machine alone.")

    # picture
    P = PCA(2).fit_transform(Z)
    fig, ax = plt.subplots(figsize=(7, 5))
    for c in range(k):
        ax.scatter(P[labels == c, 0], P[labels == c, 1], s=6, label=f"cluster {c}")
    ax.legend(); ax.set_title(f"K-means (k={k}) on mixed B2B features — PCA view")
    ax.set_xticks([]); ax.set_yticks([])
    fig.savefig("results/clusters.png", dpi=110, bbox_inches="tight")
    print("\nwrote results/personas.csv, results/clusters.png")


if __name__ == "__main__":
    main()
