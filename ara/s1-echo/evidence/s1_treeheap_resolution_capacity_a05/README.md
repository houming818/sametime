# TreeHeap Resolution Capacity A05 Evidence

## Runs

- `smoke_20k_seed20001/`: original smoke before correcting the numerical-rank
  tolerance to the stored float32 precision. Retained as a failed evidence
  interpretation record; task `532` itself completed.
- `smoke_r1_20k_seed20001/`: corrected two-arm smoke, task `533`.
- `formal_500k_seed20001/`: locked four-arm formal run, task `534`.

## Formal Result

The exact A03/A04-R1 945-token list and 500K records from each NIO source were
used. All mechanical gates passed. Final unseen-C NLL for
`16/32/64/128` leaves was `4.872615/4.868270/4.838967/4.832660`.

Increasing actual leaves increased affine and effective state rank and gave a
modest sealed-view gain. Materializing internal levels did not add independent
state: all levels reconstructed from leaves within `2.3842e-7`.

See `summary.json` in the formal directory for hashes, fixed-step curves,
storage accounting, rank spectra, checkpoint receipts and claim gates.
