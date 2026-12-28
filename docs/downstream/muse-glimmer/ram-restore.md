# Prompt restore under RAM and unified KV pressure

Package R on `muse/ram-restore` starts from upstream `6a1e889f728c662bff50916d71152465b059c69f`. It has no dependency on another downstream package. The baseline includes the outgoing-conversation save policy merged in `25c79c8105606729c5539c8cb8150cd0354f1669`. [Baseline](https://github.com/ggml-org/llama.cpp/commit/6a1e889f728c662bff50916d71152465b059c69f), [outgoing save policy](https://github.com/ggml-org/llama.cpp/pull/35898)

## R1. Protect the incoming snapshot

Erkin Eren proposed keeping the incoming snapshot during capacity eviction in #34873. The reviewed diff is based on `df52187bb1171f24e01729e6302c49a58fa617ac` and ends at `26f48e46bad2dc2df747449c2eb3495dad8d05f2`. Its SHA-256 is `5d001c98e41f197fa6ae77c79024acff20cb750521f985f8b0902b4f42542d7a`. [PR #34873](https://github.com/ggml-org/llama.cpp/pull/34873), [first revision](https://github.com/ggml-org/llama.cpp/commit/a03d80ac106e8930bab02212c160558c6b8b3158), [reviewed head](https://github.com/ggml-org/llama.cpp/commit/26f48e46bad2dc2df747449c2eb3495dad8d05f2)

Select the RAM candidate before saving the outgoing state. Protect it through obsolete-prefix pruning, byte and token pressure, and saves triggered by the retry. A save is skipped if its state and the protected snapshot cannot fit together. A hard limit can still evict the protected snapshot, in which case the retry performs a fresh lookup. Normal capacity evictions still spill to disk when configured. Disk selection still compares against the best RAM candidate on the first attempt.

The restore reports whether it found no match, succeeded, or failed with a retained source. A retry uses the failed source if it is still resident. A partial target or draft restore clears both destination sequences, prompt tokens, and checkpoints. Snapshots require nonzero target and, when present, draft sizes and complete writes. Draft-presence mismatches are rejected before either write. The state format and cache defaults stay compatible with the baseline.

The server component fixture covers the protected oldest and only entry, prefix pruning, an interrupted save, token pressure, and hard-limit invalidation. The completion fixture covers one-entry A/B/A-plus-suffix reuse and compares its output token to a cold run. The existing scheduler fixture covers a shared system prefix and a changed last user message.

Retire R1 when upstream protects the chosen source through save and retry, enforces both limits, rejects incomplete saves, and handles partial target/draft restores. Require the focused fixtures, disk-enabled controls, and cold-equivalent outputs before dropping this commit.
