# B2B Customer Segmentation — clustering → personas, with validation that goes beyond statistical separation

A small, runnable segmentation pipeline for a subscription-B2B-style customer
file (mixed categorical + continuous features): feature engineering → k
selection → K-means → **three-way validation** → business-readable persona
cards.

> **Honest scope, up front.** This runs on **synthetic data I generate** with
> planted segment structure — not any client's customer file. The planted truth
> is used only for a final audit, never by the pipeline. What this demonstrates
> is the *method and the judgment*: how clusters get validated before anyone is
> asked to believe them, and how they become personas a business team can use.

## Run it

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
python src/make_data.py && python src/segment.py
```

## The part that matters: validation beyond statistical separation

A silhouette score says "the maths separated something." It does not say "the
business can trust it." Three checks that do:

1. **Stability** — bootstrap resamples, refit, Adjusted Rand Index against the
   full-data labels. Clusters that reshuffle under resampling are artifacts,
   not segments. (Here: ARI 1.00.)
2. **Holdout generalization** — fit on 75%, assign the held-out 25% to nearest
   centroid, compare profiles. Personas that don't describe unseen customers
   aren't personas. (Here: centroid drift 0.14.)
3. **External outcome** — compare clusters on a business metric they never saw
   (`monthly_spend` is excluded from features). Real segments differ on
   outcomes, not just on the features they were built from. (Here: $417 / $197
   / $38 per cluster.)

## The k-selection judgment (why not just silhouette)

Silhouette alone picked **k=2** — "high-value vs low-value," statistically
separated and useless as personas. Stability alone allowed **k=7** — k-means
happily splits one persona in two on a minor axis (tenure) and does it
*reproducibly*, so stable over-splits exist. The pipeline therefore gates k
three ways: silhouette floor + bootstrap stability + **centroid distinctness**
(no two clusters pointing the same direction = no persona wearing two labels).
That lands on **k=3** here, and the printed audit honestly notes the trade: two
planted low-spend segments merge at this k. On real data, that granularity
trade is a decision made **with** the business — the pipeline's job is to put
the evidence on the table.

## Output

```
PERSONA CARDS
 cluster  size share  distinguishing                                          dominant_biz  avg_monthly_spend
       2   460   19%  high age (+1.0σ); high income (+1.6σ); high seats (+1.7σ)  franchise    417
       0   738   31%  high sessions_per_week (+1.2σ)                             agency       197
       1  1202   50%  low sessions; low income; low seats                        contractor    38
```

![clusters](results/clusters.png)

## Files

- `src/make_data.py` — synthetic mixed-type B2B customer file (planted truth, audit-only)
- `src/segment.py` — features → 3-gate k selection → K-means → 3-way validation → persona cards

## License

MIT.

---

**Need customer or operational data pipelines validated beyond surface charts?** I build reproducible data & analytics workflows with holdout and stability gates → **[hi@boheastill.com](mailto:hi@boheastill.com)** · **[boheastill.com](https://boheastill.com/?r=gh-b2b-seg)**
