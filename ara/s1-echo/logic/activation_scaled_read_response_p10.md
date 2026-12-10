# P10: Activation-count-scaled READ response

Date: 2026-09-28

Claim: `S1-ACTIVATION-SCALED-READ-P10-C01`

Status: `supported` (formal task `633`)

## Question

P09 showed that a full vocabulary READ matrix has useful local directions but reacts
catastrophically to parameter RMS perturbations of `0.01`. P10 tests whether a bounded
residual READ, scaled by training activation counts, preserves useful directions while
limiting output sensitivity.

## READ definitions

The P09 control is:

```text
z' = R z + b
```

with `R` initialized to the identity.

The candidate READ is:

```text
g_c = g_min + (1-g_min) * half_life / (half_life + n_c)
z'_c = z_c + gamma * g_c * tanh((Delta_R z + b)_c)
```

`n_c` is the number of training activations of output token `c`. `Delta_R` and `b`
start at zero, so every candidate exactly reproduces the baseline before intervention.

## Search and sealed validation

P10 uses a new corpus region beginning at source line 300,000. Development searches:

- `half_life`: `100, 1000, 10000`;
- `g_min`: `0, 0.01, 0.05`;
- `gamma`: `0.1, 0.3, 1.0`.

Each candidate receives normalized Gaussian parameter interventions at RMS radii
`0.001` and `0.01`. A candidate is eligible only if it contains a development unseen-
NLL improvement of at least `0.001`; eligible candidates are ranked by their worst
development NLL increase at radius `0.01`. Test uses fresh random directions.

## Gates

- P0: finite outputs, exact baseline identity, and at least 1,000 unseen test events;
- P1: at test radius `0.01`, candidate worst NLL increase is below `0.1`;
- P2: candidate worst increase is at least `5x` smaller than full READ;
- P3: candidate retains at least one test improvement of `0.001` or more;
- P4: candidate mean output KL is lower than full READ at the same radius.

Passing supports the READ response mechanism only. It does not prove gradient training,
generation, or an optimal READ.

## Formal result

Development search selected:

```text
half_life = 1000
g_min     = 0.05
gamma     = 0.1
```

At parameter RMS radius `0.01`, fresh sealed-test interventions produced:

| READ | samples | best NLL delta | mean NLL delta | worst NLL delta | improving fraction | mean KL |
|---|---:|---:|---:|---:|---:|---:|
| full vocabulary matrix | 16 | +1.036744 | +1.286769 | +1.568309 | 0.0000 | 1.300473 |
| selected residual READ | 16 | -0.002435 | +0.000510 | +0.003152 | 0.4375 | 0.000622 |

All gates passed. The selected READ reduced worst-case NLL response by roughly 498x
and mean output KL by roughly 2,092x while retaining seven improving directions out of
sixteen. Its zero-parameter state reproduced the baseline within the registered
tolerance.

This supports the bounded, activation-count-scaled READ response mechanism. It does
not show that ordinary gradient training will find the improving directions, and it
does not compare against every possible bounded residual READ without activation
scaling. Those require separate registered experiments.
