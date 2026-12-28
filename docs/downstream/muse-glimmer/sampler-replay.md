# Speculative verification and sampler replay

Package P lives on `muse/sampler-replay` and starts at llama.cpp commit `6a1e889f728c662bff50916d71152465b059c69f` (tree `94cedf13cc23939e8fd8fbd3d56f8568fb8d013e`). It has no dependency on another downstream package. The integration record tracks the downstream commit IDs and lead review.

## Origin and attribution

Pranesh Gonegandla (`praneshgo`) proposed preserving the rejection sampling RNG on restore and avoiding sampler clones when speculative verification cannot restore a checkpoint. The reviewed PR base was `3e23348afe000eb584a1536f2ee07edb01b01a26`. The proposal has two revisions. [Initial revision](https://github.com/ggml-org/llama.cpp/commit/1bf78bd7cd0b9d7dc6d7dc2d7b857f203c6a438b), [pinned head](https://github.com/ggml-org/llama.cpp/commit/fd09781077338843b43d21d19c5e1410cb7bc64f), [PR #33379](https://github.com/ggml-org/llama.cpp/pull/33379).

| Fingerprint of the pinned four-file PR diff | Value |
| --- | --- |
| SHA-256 | `f603652d9c05e86c98e5af90c935c7ab8e87c798fee3bb59ea3a2e2775b15a91` |
| Git stable patch ID | `902ca88cca6588f567b9d876d23483268574f224` |

The upstream throughput comparison reported zero checkpoint restores, so it covered the path without replay. The downstream replay fixture exercises the restore path separately. [PR discussion](https://github.com/ggml-org/llama.cpp/pull/33379#issuecomment-7284968144).

## Implementation

- The checkpoint restore rolls back the ordinary sampler chain, grammar, reasoning budget and token history. Replay samples and accepts the committed tokens, advancing that ordinary chain over those positions. Replay skips the accept and residual draws from the verifier's independent RNG, so the restore keeps that stream advanced when rejection verification ran. Synthetic acceptance still takes precedence, followed by pending replay. The full copy API continues to copy both streams and rebind the candidate view to destination storage. The replay restore shares that copy implementation and carries over the current `k_first` optimization.
- The server uses one target checkpoint predicate for checkpoint creation and for the sampler snapshot before verification. A nonempty draft needs a target checkpoint in FULL mode, or in RS mode when the original draft count exceeds the recurrent snapshot capacity. The server requires the sampler snapshot in the partial restore branch. Draft-context checkpoint handling follows the existing path.
- Seeded sampled output can differ from the baseline after a partial rejection restore because subsequent verification starts with fresh rejection draws. Greedy verification and paths without a target restore retain the existing token processing and RNG behavior.

## Tests and qualification

- `tests/test-speculative-rejection-sampling.cpp` compares replay with a seeded reference that keeps drawing continuously on fixed logits. It exercises guaranteed acceptance, mixed acceptance and rejection, residual sampling after unlikely proposals, and a grammar-masked proposal. The fixture checks full-copy reproducibility, candidate storage and the optimized top-k path, and requires a deliberately rewound stream to diverge.
- `tests/test-server-component.cpp` covers FULL, PART and NO, plus RS below, at and above the threshold, including zero capacity. `tools/server/tests/unit/test_speculative.py` checks unchanged greedy and no-draft traces, partial removal through its synthetic rejection fixture, and seeded synthetic output across two slots and slot reuse.
- Source review traced target checkpoint eligibility, sampler dispatch and restore, and the slot reset, preemption and prompt-cache handoff paths. The source checks include the pinned diff fingerprints, Git ancestry and whitespace checks, and fixture registration through the existing CMake and pytest targets. Builds, test execution and native runs were outside this stage.

## Retirement

When upstream has equivalent coverage, record its exact merge SHA and compare the ordinary copy and clone semantics, the rejection RNG policy for replay, and the strict RS cutoff at both target checkpoint sites. Before dropping the downstream commits, run the sampler and server regressions and compare seeded control and restore traces on a target that actually restores checkpoints. Keep any uncovered behavior as an explicit downstream delta.
