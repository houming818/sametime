# A08 500K Night Build

Exploratory 60-arm sweep for frequency-seeded online TreeHeap embedding.

- Host: `io.grepcode.cn`
- Data budget: 500,000 rows per locked source view
- Leaves: 16, 32, 64
- Candidate bundles: hard-u8, soft-u8, soft-b25, soft-b50-t16
- Orders: descending and ascending once; random with seeds 21001-21003
- Quality early stop: none
- Confirmatory status: exploratory only

`summary.json` is written atomically at successful completion. The taskd log
is the execution trace while the job is running.

## Result

- Task: `539`
- Runtime: `2019.5 s` taskd / `2018.35 s` experiment
- Active tokens: `945`
- Arms: `60/60`, all finite
- Mean NLL, descending/random/ascending: `5.588657/5.354101/5.627078`
- Mean seed drift, descending/random/ascending: `0.051704/0.109069/0.249329`
- Descending versus random paired drift: lower in `12/12`, mean `-0.0574`
- Descending versus random paired NLL: worse in `8/12`, mean `+0.2346`
- Descending versus random mean utilization: `-0.0564`
- Best single arm: `l16_hard-u8_random_s21001`, NLL `5.042139`
- `summary.json` SHA-256:
  `41feb54783db06627d41ef4613971a5caca7bf08cddec482b749a538cb089e61`

Interpretation: frequency-first installation strongly protects early routes,
but this sweep does not support using it as the default predictive installer.
The evidence is exploratory because sealed C was inspected across the surface.
