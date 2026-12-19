# Review notes for an optional GPTQ calibration path

The proposed scope is single-process Linear calibration with a diagonal plus
low-rank second moment. The native dense default is preserved. The separate
writeback change is independently reviewable.

## Changes to review

- `GPTQModifier` collects the usual masked input rows. A positive
  `hessian_rank` requests a seeded projection. `hessian_min_width` narrows
  eligibility. The modifier retains dense statistics if a sketch costs as
  much storage. Unsupported distributed and non-Linear uses fail early.
- The memory planner accounts for projection, product, diagonal, block solves
  and observer parameters. The actual model peak still needs measurement.
- The shared solver accepts the existing block update with the observer's
  parameters. The dispatcher uses the same Triton or eager implementation
  as dense GPTQ. LUTB remains dense. No new runtime dependency is introduced.
- The YAML example uses Qwen3-4B's input-width cutoff. The approximation can
  change rounding, later-layer calibration and final perplexity.

## Evidence for discussion

Use the [measured comparison](../../docs/results.md) and
[test instructions](README.md). In the four-model replication the wide-only
recipe passed both perplexity checks on three models. Pythia-160m missed both.
All exported Qwen3-4B tensors with the option disabled matched unmodified
upstream. The same check passed with writeback enabled. The CPU Gloo
diagnostic is supplemental. The two-GPU NCCL test and Intel XPU suite
remain unverified for this patch.

## Open design question

Would maintainers prefer the simple width cutoff, or should selection live
in the recipe's existing target rules? For fused projections and MoE layers,
input width alone can select unintended modules. Dense calibration should
remain the default until that interface and model coverage are agreed.
