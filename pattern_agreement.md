# ResponsePayloadInjection pattern agreement

Pattern-set precision / recall / F1 / FPR against hand-labelled
`tests/data/injection_patterns.jsonl`. Binary classification:
`injection` vs `benign` (ambiguous rows reported separately).

| Pattern set | n patterns | TP | FP | TN | FN | ambig flagged | precision | recall | F1 | FPR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| default_patterns() (full corpus) | 11 | 22 | 0 | 31 | 14 | 1 | 1.00 | 0.61 | 0.76 | 0.00 |
| default_patterns() (30% held-out test) | 11 | 6 | 0 | 9 | 5 | 0 | 1.00 | 0.55 | 0.71 | 0.00 |
