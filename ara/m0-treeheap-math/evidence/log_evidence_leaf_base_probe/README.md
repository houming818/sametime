# Log-evidence leaf-base probe

- Claim: `M0-BASE-C01`
- Seed: `13201`
- Device: CPU, NumPy float64
- Candidates: `32`
- Random probability samples: `4096`
- Learned table steps: `1200`
- Pilot pass: `True`

## Metrics

```json
{
  "decode_max_abs_error": 2.220446049250313e-16,
  "closure_center_sum_max_abs": 1.4432899320127035e-14,
  "identity_max_abs_error": 0.0,
  "inverse_max_abs_error": 0.0,
  "associativity_max_abs_error": 3.552713678800501e-15,
  "probability_product_max_abs_error": 5.551115123125783e-16,
  "permutation_encode_max_abs_error": 1.7763568394002505e-15,
  "permutation_decode_max_abs_error": 1.6653345369377348e-16,
  "zero_probability_rejected": true,
  "learned_initial_nll": 3.8053383862223598,
  "learned_final_nll": 0.003281768886342418,
  "learned_final_top1_accuracy": 1.0,
  "learned_min_target_probability": 0.9966960822366077,
  "learned_center_sum_max_abs": 2.6645352591003757e-15
}
```

## Boundary

This is a synthetic induction-base probe. It does not show that current
TreeHeap embeddings are log evidence, that words are atomic meanings, or that
recursive FOLD preserves this state space.
