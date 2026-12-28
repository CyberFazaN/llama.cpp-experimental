# Live SWA prompt reuse

## Provenance

- Package S on `muse/swa-reuse`, based on upstream llama.cpp `6a1e889f728c662bff50916d71152465b059c69f`. It has no downstream package dependencies.
- Giovanni Petrantoni (`sinkingsugar`) proposed the target origin condition and the 128-position regression in [PR #35292](https://github.com/ggml-org/llama.cpp/pull/35292). The reviewed PR head is [`4281a834d1c6d3a98dff7043d1816f73383057d1`](https://github.com/ggml-org/llama.cpp/commit/4281a834d1c6d3a98dff7043d1816f73383057d1), with PR base `80d05b1e6341d6b2c40833417e9b9ce9ea82d3b7` and diff SHA-256 `4518f25bd1030e4ad9d6ecffb6877db780a16dc492823f0140e15415aca3af97`.
- `erlengzi-code` reported the same short-prompt fallback in [issue #35879](https://github.com/ggml-org/llama.cpp/issues/35879), which was closed as a duplicate. The downstream package adds the DFlash2 condition and regression coverage. The integration record tracks the downstream commit and review.

## Reuse conditions

The live target SWA state can be reused when it still retains position zero, even when the ordinary minimum-position threshold is zero. The server computes that threshold from sequence positions. It still replays the final token of an identical prompt for logits. The new condition only applies to a positive target SWA window. The existing threshold, checkpoint search order and checkpoint position bounds also apply on the original paths for longer windows, recurrent and hybrid memory, full-window configuration and exact checkpoint sharing.

When the origin condition admits live target reuse with an independent bounded DFlash2 draft, the first evaluated position `pos_eval` needs draft history from `max(0, pos_eval - n_swa_dft + 1)` through `pos_eval - 1`. An empty interval needs no draft history. Otherwise the retained minimum and maximum must cover the interval. The server takes the effective window from the loaded draft model and only reads the draft sequence bounds when the new condition is reached. If the bound fails, the existing backward checkpoint search can restore earlier paired state. During that search it skips target-only checkpoints because a restore of their empty draft payload would leave the missing history in place. If no eligible checkpoint exists, the server reprocesses the prompt.

The endpoint check relies on the loaded sequence's committed history. It cannot detect interior holes, and DFlash2 can deliberately skip pinned media rows. Mixed-microbatch eviction during speculative verification still needs native qualification. Prompt sharing eligibility, speculative state capture and cache layout are outside this package.

## Regressions and validation

- `tests/test-server-component.cpp` covers the source PR's same 110-token prompt and cut at 104, extends coverage across the window boundary and checks checkpoint order, missing draft history, empty history, media positions, recurrent memory and the exact donor probe. The MTMD test image is a single 4-by-4 M-RoPE grid, so its 16 tokens occupy four sequence positions. The existing hash test derives its token count from the image, and the MTMD C API test checks decoder geometry and serialization round-tripping.
- `tools/server/tests/unit/test_swa_reuse.py` compares greedy live and cold continuations on identical input, append and cut-and-append, including the cached and processed prompt counts. The optional DFlash2 test uses local target and draft GGUFs selected by `SWA_REUSE_TARGET` and `SWA_REUSE_DRAFT`. It restores a target-only saved slot after enabling DFlash2 and checks that the missing draft prefix forces full reprocessing with the same continuation as the cold paired run.
- The existing completion and slot-save checkpoint tests warm beyond their 256-cell padded SWA cache before branching. That makes them exercise checkpoint restore and corruption fallback after live origin reuse becomes available for short prompts.
- Source review traced slot admission, paired bounds, checkpoint eligibility and restoration, checkpoint pruning, truncation and final-token replay. The PR diff fingerprint and Git whitespace checks were verified. The authored and adapted tests, build matrix, native inference and performance measurements are pending.

## Retirement

Record the upstream revision once it covers the live target-origin case and independent bounded draft eligibility. Before dropping the package, verify equivalent checkpoint fallback for lost draft history, the window and media fixtures, and deterministic cold continuation with and without draft across identical, appended and cut prompts. Keep the paired-state guard until upstream covers it. Qualify speculative eviction separately on a bounded target under multi-slot unified pressure with a mixed microbatch and rejection. Compare committed positions and continuation logits with serialized decoding before retiring the downstream validation gate.
