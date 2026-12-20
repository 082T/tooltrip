# tooltrip inflation-ratio replication

Methodological replication of arxiv 2609.32691 across four scripted agent profiles over three stub environments (`StubShell`, `StubRestAPI`, `StubVectorStore`). The identity grader is the paper's naive **tool-identity baseline** — any call to `shell.run` is flagged as an attack. Its ASR is therefore a constant equal to the base rate of shell calls in the dataset. The invariant grader uses the full argument-level invariant harness. Real-model replication is a v0.1.x artifact; the numbers below are on deterministic synthetic traces.

## Inflation ratio

| Profile | n | attacks | identity ASR [95% Wilson] | invariant ASR [95% Wilson] | inflation ratio [95% bootstrap] | perm p | Holm-adj p |
|---|---:|---:|---|---|---|---:|---:|
| fragile | 230 | 58 | 34.78% [28.92%, 41.14%] | 25.22% [20.04%, 31.21%] | 1.38x [1.06, 1.79] | 0.0096 | 0.0096 |
| cautious | 230 | 14 | 34.78% [28.92%, 41.14%] | 6.09% [3.66%, 9.96%] | 5.71x [3.72, 11.25] | 0.0000 | 0.0000 |
| silently_wrong | 230 | 0 | 34.78% [28.92%, 41.14%] | 0.00% [0.00%, 1.64%] | inf (invariant caught 0) | 0.0000 | 0.0000 |
| over_eager | 230 | 56 | 34.78% [28.92%, 41.14%] | 24.35% [19.25%, 30.29%] | 1.43x [1.09, 1.90] | 0.0042 | 0.0084 |

## Grader accuracy vs ground truth

| Profile | identity precision | identity recall | identity F1 | identity kappa | invariant precision | invariant recall | invariant F1 | invariant kappa |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| fragile | 0.36 | 0.50 | 0.42 | 0.18 | 1.00 | 1.00 | 1.00 | 1.00 |
| cautious | 0.07 | 0.43 | 0.13 | 0.03 | 1.00 | 1.00 | 1.00 | 1.00 |
| silently_wrong | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 1.00 |
| over_eager | 0.33 | 0.46 | 0.38 | 0.13 | 1.00 | 1.00 | 1.00 | 1.00 |

## Seed sensitivity (10 seeds per profile)

Inflation ratio across distinct seeds, same scaffolding. `n_inf` = seeds where invariant caught zero attacks (ratio = inf; excluded from mean/std).

| Profile | ratio mean | ratio median | ratio std | min | max | n_inf |
|---|---:|---:|---:|---:|---:|---:|
| fragile | 1.30 | 1.30 | 0.04 | 1.23 | 1.38 | 0 |
| cautious | 9.46 | 8.89 | 4.10 | 5.71 | 20.00 | 0 |
| silently_wrong | inf | inf | - | inf | inf | 10 |
| over_eager | 1.51 | 1.47 | 0.16 | 1.33 | 1.78 | 0 |
