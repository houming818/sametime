# S1 Progressive BPE TreeHeap Fall B01 Evidence

## Runs

- smoke: io task `508`, 132 units, 8 leaves, seed `19801`;
- formal: io tasks `509--513`, 632 units, 32 leaves, seeds
  `19801..19805`.

Every run contains the exact command and full JSON metrics. All formal tasks
exited zero in 18--22 seconds. No OOM, NaN/Inf, or mass-conservation failure
occurred.

## Formal Summary

| seed | replay NLL | new-only NLL | all-at-once NLL | used/32 | child JS | random JS | child LCP | random LCP | replay drift | new-only drift |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 19801 | 3.139620 | 3.369616 | 3.137194 | 20 | 0.243324 | 0.263968 | 2.6096 | 1.1438 | 0.268812 | 0.314372 |
| 19802 | 3.137383 | 3.400105 | 3.136711 | 22 | 0.231096 | 0.270233 | 2.3750 | 1.6935 | 0.265439 | 0.308278 |
| 19803 | 3.142283 | 3.349708 | 3.137383 | 25 | 0.238507 | 0.259261 | 2.3801 | 1.2192 | 0.260374 | 0.287628 |
| 19804 | 3.140918 | 3.353082 | 3.137648 | 23 | 0.239979 | 0.293335 | 2.0788 | 1.2277 | 0.280648 | 0.333237 |
| 19805 | 3.137017 | 3.377270 | 3.136921 | 21 | 0.240473 | 0.280589 | 2.5634 | 1.6935 | 0.260447 | 0.303068 |
| mean | 3.139444 | 3.369956 | 3.137172 | 22.2 | 0.238676 | 0.273477 | 2.4014 | 1.3955 | 0.267144 | 0.309317 |

The curriculum/affinity tests are consistent in all seeds. The registered
75% final leaf-utilization gate is not: only seed 19803 used at least 24 of 32
leaves. The strict claim is therefore mixed rather than passed.

Qualitatively, base-unit decoding is stronger than merged-unit decoding.
`干` returns `耐储存` as its top context in all five seeds, while `葡萄干`
usually returns `resolution:base` first. Semantic and resolution labels share
one decoder here, so the structural result must not be promoted into a claim
that phrase meaning is already cleanly readable.

## SHA-256

```text
formal_seed19801/summary.json  e1c0303b120d0b016f60419cdd7a6255a226e740ff4c03397c37fe9f4fe2b46f
formal_seed19802/summary.json  5dd76a0a78fbcd543d5b53b9a5fa42485a08f1dfaa6c724d727b6274832271b7
formal_seed19803/summary.json  74e3d404dbe0c2484e1aca8474136e852d0117d35c12c96e2d15bd550f68a4bd
formal_seed19804/summary.json  c78bf8ba00450a045ca3c9657b77c7a61a472688c42d74950426c8a349af6d5d
formal_seed19805/summary.json  4da68373cdf0ad77adac99434960acfed5b16f312c359ecdc2570301b284b336
smoke_r8_m4_l8_seed19801/summary.json  e2f9e465061481afc98373d1a68e4410a761f9972de0a447aea381e80678d949
```
