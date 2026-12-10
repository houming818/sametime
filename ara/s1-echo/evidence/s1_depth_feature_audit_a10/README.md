# A10 Depth Feature Audit Evidence

## Runs

- task `542`: `20K/source` smoke, completed in `69.4s`;
- task `543`: frozen `500K/source` reconstruction, completed in `1333.0s`.

## Reconstruction result

- contract valid: `true`;
- active token count: `945`;
- sealed-C NLL: `4.992762973593261`;
- leaf utilization: `0.90625` (`29/32`);
- target-id SHA-256:
  `f01e8fd8e9f531cff7496994bb399fe1610772b8106115fcb2253010c5702007`;
- tree SHA-256:
  `7965a3671224c63b4f3c2fdca8a8979b32ed14c1e104fc0e720e41cecc38f2e6`;
- script SHA-256:
  `b7210ff84d5d007e4bbd9e1744de8a68fb6b6091c12438cd3b00ae017cbe774a`.

## Files

- `smoke_20k/summary.json`: smoke metrics and 31-node audit;
- `smoke_20k/node_report.md`: readable smoke node report;
- `smoke_20k/taskd-542.log`: task receipt and output;
- `formal_500k_best_arm/summary.json`: formal metrics, hashes and full node audit;
- `formal_500k_best_arm/node_report.md`: readable formal report;
- `formal_500k_best_arm/taskd-543.log`: task receipt and output.

## Claim boundary

The formal tree contains reproducible numerical discriminants. The strongest
observed axes are language/script and surface form. This evidence does not by
itself prove semantic taxonomy, sentence FOLD, READ, translation, or
generation.
