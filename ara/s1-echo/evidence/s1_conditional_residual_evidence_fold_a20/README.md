# A20 Conditional-Residual Evidence FOLD

Claim: `S1-CONDITIONAL-RESIDUAL-FOLD-A20-C01`

Status: supported by the formal `seed=20261001` run.

The experiment compares matched recursive context-field codecs at dimensions
`4/8/16`. Every formal arm completed 200 epochs, remained finite, and reloaded
its checkpoint with exact output equality.

The explicit no-input global-prior Test NLL is `5.555696`. The strongest arm is
`evidence_fold` at dimension 16:

```text
Test NLL             5.467703
Test PPL             236.915
gain over prior      0.087993
root-shuffle damage  0.186255
root effective rank  8.327
```

The preregistered primary `evidence_multiscale` arm also passes all registered
gates, but the fixed multiscale auxiliary weight does not improve final-depth
NLL over plain evidence FOLD.

This evidence supports a stronger token-conditioned root channel in this
fixed-topology component task. It does not establish learned context topology,
sentence generation, translation, semantic grounding, or superiority to a
Transformer.

Formal summary:

```text
formal_seed20261001/summary.json
```

Taskd logs:

```text
taskd_logs/643.log  smoke
taskd_logs/644.log  formal
```
