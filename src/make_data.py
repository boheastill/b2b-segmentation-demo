"""
Synthetic B2B subscription customer file (mixed categorical + continuous).

Honesty: this is generated data with *planted* segment structure, built so the
whole pipeline — feature engineering, clustering, and validation — can run and
be judged end to end without anyone's real customer file. The planted truth is
NOT used anywhere in the analysis; it exists only so you can audit afterwards
whether the method recovered real structure.

Design detail that matters: `monthly_spend` (the business outcome) is generated
to *correlate* with the hidden segments but is EXCLUDED from clustering — so it
can serve as an external validation column ("do the clusters differ on a metric
they never saw?").
"""
import numpy as np
import pandas as pd

RNG = np.random.default_rng(11)
N = 2400

# hidden segments (the "truth" we plant, never shown to the pipeline)
SEGMENTS = {
    # name              share  income(k)  age    seats  sessions/wk  spend($)
    "solo_operators":   (0.35, (55, 12),  (44, 9),  (1, 1),   (2.5, 1.0), (49, 10)),
    "smb_teams":        (0.30, (95, 18),  (38, 7),  (6, 2),   (9.0, 2.5), (190, 35)),
    "franchise_owners": (0.20, (150, 30), (50, 8),  (14, 4),  (5.0, 1.5), (420, 80)),
    "hobbyists":        (0.15, (42, 10),  (31, 6),  (1, 1),   (0.8, 0.4), (12, 5)),
}
BIZ_TYPES = {
    "solo_operators":   (["contractor", "consultant", "retail"], [0.5, 0.3, 0.2]),
    "smb_teams":        (["agency", "retail", "clinic"],         [0.45, 0.3, 0.25]),
    "franchise_owners": (["franchise", "clinic", "retail"],      [0.6, 0.25, 0.15]),
    "hobbyists":        (["contractor", "creator", "retail"],    [0.4, 0.45, 0.15]),
}


def main(path="results/customers.csv"):
    rows = []
    for seg, (share, inc, age, seats, sess, spend) in SEGMENTS.items():
        n = int(N * share)
        biz_vals, biz_p = BIZ_TYPES[seg]
        for _ in range(n):
            rows.append({
                "household_income_k": max(15, RNG.normal(*inc)),
                "age": int(np.clip(RNG.normal(*age), 20, 75)),
                "business_type": RNG.choice(biz_vals, p=biz_p),
                "seats": max(1, int(RNG.normal(*seats))),
                "sessions_per_week": max(0.1, RNG.normal(*sess)),
                "tenure_months": max(1, int(RNG.gamma(2.2, 9))),
                "monthly_spend": max(5, RNG.normal(*spend)),   # outcome: NOT a feature
                "_truth": seg,                                  # audit only
            })
    df = pd.DataFrame(rows).sample(frac=1, random_state=7).reset_index(drop=True)
    df.to_csv(path, index=False)
    print(f"wrote {path}  ({len(df)} rows)")


if __name__ == "__main__":
    main()
