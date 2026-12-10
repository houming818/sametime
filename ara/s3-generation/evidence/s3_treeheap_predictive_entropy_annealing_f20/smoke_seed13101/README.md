# S3-TREEHEAP-PREDICTIVE-ENTROPY-ANNEALING-F20

- Oracle gates: `{'O0_exact_fold_closure': True, 'P0_expected_true_nll_nonincreasing': True, 'P1_expected_predictive_entropy_nonincreasing': True}`
- Checkpoint gates: `{'O0_finite': True, 'O1_frozen_checkpoint': True, 'O2_label_shuffle_near_chance': True, 'P2_fold_effective_annealing': False, 'P3_read_effective_annealing': False, 'P4_fold_majority_adjacent_steps': False}`
- Runtime seconds: `41.39`

Lower predictive entropy counts as effective annealing only when true-label NLL/BCE also improves; otherwise it is wrong confident collapse.
