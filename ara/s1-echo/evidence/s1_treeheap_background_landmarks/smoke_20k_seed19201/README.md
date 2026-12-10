# TreeHeap Background Landmarks

Level: `BG1`

```json
{
  "nll": {
    "tree": {
      "mean": 4.980355262756348,
      "std": 0.0010104179382324219,
      "min": 4.979344844818115,
      "max": 4.98136568069458,
      "n": 2
    },
    "random": {
      "mean": 5.109223365783691,
      "std": 0.003470897674560547,
      "min": 5.105752468109131,
      "max": 5.112694263458252,
      "n": 2
    },
    "global": {
      "mean": 5.1766252517700195,
      "std": 1.33514404296875e-05,
      "min": 5.17661190032959,
      "max": 5.176638603210449,
      "n": 2
    }
  },
  "stability": {
    "tree": 0.14407352344911475,
    "random": 0.017534811758638472
  },
  "simlex": {
    "pairs": 25,
    "rho": {
      "tree": -0.1681092548889134,
      "random": 0.10274417105818504,
      "hellinger": -0.03808424767506276,
      "sgns": -0.18734372341167235,
      "frequency": 0.07039815479329782
    },
    "by_pos": {
      "N": {
        "pairs": 11,
        "rho": {
          "tree": -0.10933969141876924,
          "random": 0.3775643656464899,
          "hellinger": 0.050114025233602574,
          "sgns": -0.3553539971110001,
          "frequency": 0.08200476856407694
        }
      },
      "V": {
        "pairs": 12,
        "rho": {
          "tree": -0.36363636363636365,
          "random": -0.01472540071236609,
          "hellinger": 0.27972027972027974,
          "sgns": 0.07692307692307693,
          "frequency": -0.26573426573426573
        }
      },
      "A": {
        "pairs": 2,
        "rho": {
          "tree": 1.0,
          "random": 0.0,
          "hellinger": -1.0,
          "sgns": 1.0,
          "frequency": 1.0
        }
      }
    }
  },
  "gates": {
    "simlex_covered_pairs_ge_300": false,
    "tree_simlex_rho_ge_0_12": false,
    "tree_minus_random_rho_ge_0_05": false,
    "tree_minus_frequency_rho_ge_0_03": false,
    "tree_sgns_retention_ge_0_35": false,
    "tree_nll_better_than_global": true,
    "tree_nll_better_than_random": true,
    "tree_stability_better_than_random": true,
    "mean_utilization_ge_0_75": true,
    "mean_occupancy_entropy_ge_0_75": true,
    "conservation_le_1e_5": true
  }
}
```
