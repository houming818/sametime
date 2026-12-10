# TreeHeap Background Landmarks

Level: `BG1`

```json
{
  "nll": {
    "tree": {
      "mean": 6.448286215464274,
      "std": 0.0020654624217882047,
      "min": 6.445403575897217,
      "max": 6.450136184692383,
      "n": 3
    },
    "random": {
      "mean": 6.603859265645345,
      "std": 0.002736402904004427,
      "min": 6.601655960083008,
      "max": 6.607716083526611,
      "n": 3
    },
    "global": {
      "mean": 6.775830109914144,
      "std": 2.1692451525833282e-05,
      "min": 6.775814533233643,
      "max": 6.775860786437988,
      "n": 3
    }
  },
  "stability": {
    "tree": 0.04008121915264418,
    "random": 0.0013745704467353955
  },
  "simlex": {
    "pairs": 345,
    "rho": {
      "tree": 0.14766898002320306,
      "random": 0.02101283511215059,
      "hellinger": 0.04833445823280777,
      "sgns": -0.06788020323263101,
      "frequency": 0.12356823375693161
    },
    "by_pos": {
      "N": {
        "pairs": 197,
        "rho": {
          "tree": 0.11834916561926281,
          "random": -0.0012227299865474367,
          "hellinger": 0.1236449831588292,
          "sgns": -0.11436711608048875,
          "frequency": 0.17295008508433019
        }
      },
      "V": {
        "pairs": 109,
        "rho": {
          "tree": 0.09246580907522085,
          "random": 0.05330035073305987,
          "hellinger": -0.12530495660296279,
          "sgns": -0.11877605031446435,
          "frequency": 0.06407039549401547
        }
      },
      "A": {
        "pairs": 39,
        "rho": {
          "tree": 0.40153853991400895,
          "random": 0.1029295018008165,
          "hellinger": 0.1788552054519924,
          "sgns": -0.04342325022009323,
          "frequency": 0.179766182729337
        }
      }
    }
  },
  "gates": {
    "simlex_covered_pairs_ge_300": true,
    "tree_simlex_rho_ge_0_12": true,
    "tree_minus_random_rho_ge_0_05": true,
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
