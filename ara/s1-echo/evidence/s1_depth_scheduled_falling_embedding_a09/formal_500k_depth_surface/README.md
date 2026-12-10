# A09 500K Depth-Schedule Surface

Exploratory replication of the task-540 depth-schedule reversal.

- Data: 500,000 rows per locked A/B/C source view
- Active vocabulary: expected 945 locked units
- Leaves: 16, 32, 64
- Schedules: uniform, mild coarse balance, strong coarse balance, reversed
- Orders: descending once; random with seeds 21001-21003
- Expected arms: 48
- Update: hard reached-node sufficient statistics in every arm
- Quality early stop: none

The reversed schedule remains labeled as the original negative control. The
formal run tests whether its fine-depth capacity pressure reproduces across
resolution and random-order controls.

## Result

- Task: `541`
- Runtime: `1761.6 s` taskd / `1760.42 s` experiment
- Active tokens: `945`
- Arms: `48/48`, all finite
- Reversed aggregate NLL/utilization: `5.161707/0.746094`
- Uniform aggregate NLL/utilization: `5.266609/0.609375`
- Reversed/uniform seed drift: `0.065390/0.035811`
- Best arm: `l32_reverse-c16f2_random_s21003`, NLL `4.992763`
- `summary.json` SHA-256:
  `342b30db710ea44e0ffbf49745057b8fd34f536dd6fe1a62962eb40ec042ab56`

Interpretation: strong fine-depth capacity pressure improves this embedding
installer, but does not repair coarse subtree starvation or establish any
sentence FOLD/READ result.
