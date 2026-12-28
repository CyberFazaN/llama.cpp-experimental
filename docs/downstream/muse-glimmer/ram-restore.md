# Prompt restore under RAM and unified KV pressure

Package R on `muse/ram-restore` starts from upstream `6a1e889f728c662bff50916d71152465b059c69f`. It has no dependency on another downstream package. The baseline includes the outgoing-conversation save policy merged in `25c79c8105606729c5539c8cb8150cd0354f1669`. [Baseline](https://github.com/ggml-org/llama.cpp/commit/6a1e889f728c662bff50916d71152465b059c69f), [outgoing save policy](https://github.com/ggml-org/llama.cpp/pull/35898)

## R1. Protect the incoming snapshot

Erkin Eren proposed keeping the incoming snapshot during capacity eviction in #34873. The reviewed diff is based on `df52187bb1171f24e01729e6302c49a58fa617ac` and ends at `26f48e46bad2dc2df747449c2eb3495dad8d05f2`. Its SHA-256 is `5d001c98e41f197fa6ae77c79024acff20cb750521f985f8b0902b4f42542d7a`. [PR #34873](https://github.com/ggml-org/llama.cpp/pull/34873), [first revision](https://github.com/ggml-org/llama.cpp/commit/a03d80ac106e8930bab02212c160558c6b8b3158), [reviewed head](https://github.com/ggml-org/llama.cpp/commit/26f48e46bad2dc2df747449c2eb3495dad8d05f2)

Select the RAM candidate before saving the outgoing state. Protect it through obsolete-prefix pruning, byte and token pressure, and saves triggered by the retry. A save is skipped if its state and the protected snapshot cannot fit together. A hard limit can still evict the protected snapshot, in which case the retry performs a fresh lookup. Normal capacity evictions still spill to disk when configured. Disk selection still compares against the best RAM candidate on the first attempt.

The restore reports whether it found no match, succeeded, or failed with a retained source. A retry uses the failed source if it is still resident. A partial target or draft restore clears both destination sequences, prompt tokens, and checkpoints. Snapshots require nonzero target and, when present, draft sizes and complete writes. Draft-presence mismatches are rejected before either write. The state format and cache defaults stay compatible with the baseline.

The server component fixture covers the protected oldest and only entry, prefix pruning, an interrupted save, token pressure, hard-limit invalidation, and a draft-presence mismatch. The completion fixture covers one-entry A/B/A-plus-suffix reuse and compares its output token to a cold run. The existing scheduler fixture covers a shared system prefix and a changed last user message.

Retire R1 when upstream protects the chosen source through save and retry, enforces both limits, rejects incomplete saves, and handles partial target/draft restores. Require the focused fixtures, disk-enabled controls, and cold-equivalent outputs before dropping this commit.

## R2. Reclaim a displaced prompt during the retry

router0mail proposed freeing a taken-over slot before retrying in #35873. The reviewed diff is based on `5090ef2882aa8c665218b633b840ef48afd186c0` and ends at `8963beb213d7a6d5e485e6ab86206bb7f1eb9da2`. Its SHA-256 is `8e00481d6e5ff93bfa9d926341b2be0365c1f983d7ca155a8bb191471148d36a`. [PR #35873](https://github.com/ggml-org/llama.cpp/pull/35873), [reviewed head](https://github.com/ggml-org/llama.cpp/commit/8963beb213d7a6d5e485e6ab86206bb7f1eb9da2)

An independent text completion can carry a task ID for an untouched outgoing prompt when the new prompt retains less than half of it and an exact compatible RAM snapshot exists. The task ID is installed after successful launch. Processing, release, prompt replacement, copies, and preemption invalidate it. If a RAM restore fails and the unified cache's idle-slot pass leaves that source resident, the retry may clear one matching displaced prompt with live KV rows. The destination and candidate must have matching draft presence and the candidate must still match the old text and adapters. A donor with a waiting dependent, shared cells, or pending batch and replay state is ineligible. A source promoted from disk on the failed attempt is ineligible for extra reclamation.

Reclamation removes both sequences and their cached tokens and checkpoints while preserving the incoming task's system and user message boundaries and its assigned adapters. Slot release clears the output batch index before the slot can be reassigned. The scheduler's existing LCP and LRU policy still chooses the slot and decides when to save, including the last-user-message policy in #35898.

The server fixtures cover paired LCP and LRU submissions with two and four slots, row sharing disabled for base-cache pressure, and ordinary bounded SWA with a 300-token window. They assert the reclamation and retry events, bounded reprocessing, and cold-equivalent output for both requests. Negative fixtures cover 49, 50, and 51 percent overlap after reassigning a previously marked slot, an unavailable exact RAM backup, a waiting dependent, cache disabled, idle policy disabled, and fixed KV. A disk-backed fault fixture corrupts the draft sequence magic after a valid target payload, exercises two attempts and a cold fallback, then checks a clean continuation. Component coverage checks exact text, draft presence, adapter scale and preservation of assigned metadata.

Retire R2 when upstream proves the displaced live prompt matches a still-resident RAM source and preserves task and donor ownership through the retry. Require the paired pressure, stale-assignment, boundary, adapter, donor and cold-output fixtures, including bounded SWA and target/draft cleanup. Qualification should also exercise cancellation before processing and parent/child and already-shared paths.

## Validation status

Source review traced request admission, cache selection and eviction, paired restore cleanup, task and batch-index reset, and donor wait and copy. The patch fingerprints were verified against the pinned source diffs. Git whitespace and scope checks and Python syntax parsing were performed. Build, component tests, server fixtures, and native inference remain pending.
