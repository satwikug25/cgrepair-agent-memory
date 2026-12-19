# Counterexample-guided local repair — results (`base1_openai`)

## Regression mining

- transitions examined: 32
- transitions with a recent gain on A: 30
- candidate regressions (success at t-1, failure at t on A): 65
- confirmed after 2 extra samples: 25
- cases used: 25

## Per-method results on held-out set C (mean over cases)

| method | n | commit% | old_recovery [95% CI] | recent_retention | heldout_acc | new_regr | edit_tok | calls | cost $ | success% |
|---|---|---|---|---|---|---|---|---|---|---|
| no_repair | 25 | 100 | 0.060 [0.000, 0.160] | 0.905 | 0.787 | 0.00 | 0.0 | 0.0 | 0.0000 | 8 |
| rollback | 25 | 100 | 0.760 [0.600, 0.880] | 0.322 | 0.581 | 14.00 | 519.8 | 0.0 | 0.0000 | 16 |
| raw_episode | 25 | 100 | 0.240 [0.100, 0.380] | 0.879 | 0.774 | 2.24 | 22.0 | 0.0 | 0.0000 | 20 |
| full_rewrite | 25 | 80 | 0.720 [0.560, 0.880] | 0.857 | 0.807 | 1.88 | 25.8 | 24.4 | 0.0607 | 40 |
| local_patch | 25 | 64 | 0.600 [0.420, 0.760] | 0.891 | 0.811 | 1.16 | 4.9 | 22.6 | 0.0370 | 52 |
| local_patch_no_cex | 25 | 24 | 0.220 [0.080, 0.380] | 0.883 | 0.788 | 0.32 | 0.7 | 21.6 | 0.0387 | 20 |
| local_patch_no_locality | 25 | 68 | 0.580 [0.380, 0.780] | 0.867 | 0.808 | 1.68 | 7.0 | 24.4 | 0.0651 | 36 |

*success% = old task recovered on ≥ half its C items and recent-task accuracy not below no-repair. commit% for validated methods = share of cases where a candidate passed the acceptance rule.*

## Paired per-case comparison: local_patch vs each method

| vs | old_recovery W/T/L | recent_retention W/T/L | heldout W/T/L |
|---|---|---|---|
| no_repair | 16/9/0 | 2/19/4 | 14/10/1 |
| rollback | 4/11/10 | 21/4/0 | 18/5/2 |
| raw_episode | 15/7/3 | 7/11/7 | 17/4/4 |
| full_rewrite | 6/10/9 | 7/16/2 | 9/8/8 |
| local_patch_no_cex | 11/14/0 | 4/17/4 | 11/13/1 |
| local_patch_no_locality | 8/10/7 | 7/16/2 | 10/9/6 |

## Regression mechanisms (auto-labelled; manual labels override)

| mechanism | cases | no_repair success% | rollback success% | raw_episode success% | full_rewrite success% | local_patch success% | local_patch_no_cex success% | local_patch_no_locality success% |
|---|---|---|---|---|---|---|---|---|
| other | 11 | 9 | 18 | 27 | 64 | 64 | 27 | 55 |
| misgrouping | 6 | 0 | 0 | 33 | 0 | 17 | 0 | 0 |
| faulty_procedure | 4 | 25 | 50 | 0 | 25 | 75 | 50 | 50 |
| retrieval_failure | 3 | 0 | 0 | 0 | 67 | 67 | 0 | 33 |
| lost_condition | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

![accuracy vs cost](accuracy_cost.png)
