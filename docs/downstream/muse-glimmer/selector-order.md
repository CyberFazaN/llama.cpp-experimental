# DFlash2 selector graph order

Package G on `muse/selector-order` is based on upstream commit `6a1e889f728c662bff50916d71152465b059c69f`. It has no downstream package dependencies.

## Source

Carlos Morales (`moralec`) identified the vocabulary-sized selector copy in PR #35918. Its base was `5595b906da7fe0e9b60bdfa70ad657db6ca9e230` and its head was `022813a2e87e18ee84ff37aee404df059886a9ff`. The archived one-file PR diff has SHA-256 `532cf6a63d380186cc729b20824507d5f8eb8c9a9ca5a14b2e4a58ae8a36c2fc` and stable Git patch ID `7f816942436477d531856251054ad394bfac4116`. [PR #35918](https://github.com/ggml-org/llama.cpp/pull/35918), [source commit](https://github.com/ggml-org/llama.cpp/commit/022813a2e87e18ee84ff37aee404df059886a9ff)

Dave Andersen (`dave-andersen`) proposed expanding unary then gate in discussion comment `8082217598`. The archived comments response has SHA-256 `b185735b4aece047b8aaf5019867cc9dfe5c47dabd30b1d7dfaa9eddc74cd92e`. His scheduler traces used a stack with other changes and different hardware. [Graph-order alternative](https://github.com/ggml-org/llama.cpp/pull/35918#issuecomment-8082217598)

## Change

For blocks with more than one candidate-lattice row, expand the existing unary reshape first and the existing gate second. This places the final head logits, TOP_K and GET_ROWS together in traversal, then visits the draft gate before the anchor fill and transition scores. The scheduler continues to decide placement using input buffers and operation support. This matters when a host buffer names a GPU device or a backend lacks TOP_K support.

The selector retains the null-token early return, the anchor-only path for one-row blocks, and final packed graph expansion. The arithmetic, output callback and lattice layout are preserved. The private builder moved to `src/models/dflash2-selector.h` so the production path and fixture use the same graph construction.

## Verification

The `test-dflash2-selector` fixture inspects the production builder's node dependencies and order and checks the packed lattice against a CPU reference. It supplies padded and remapped head outputs, covers two sequences with one, two and longer block sizes, and checks null tokens, block-size clamping, anchor fill, transition scores, zero padding and post-score softcapping. It compares candidate scores at the top-k boundary and checks each transition against the corresponding selected token IDs, allowing any order and valid selection at ties. The test discovers the CPU backend through the registry and is registered where the CPU backend and internal llama symbols are available.

Source review checked the pinned fingerprints, the moved selector against its baseline, graph order, CMake registration and the scheduler's support-gated placement path. Build and runtime checks remain pending.

For qualification, compare the baseline and this change on single-device controls, reversed whole-layer splits, a host-backed CPU head and a backend lacking TOP_K. Include CUDA with Vulkan and CUDA with HIP wherever feasible. Require CPU fallback and lattice parity, no extra anchor work or split round trips, and removal of the vocabulary-sized selector copy where the head backend supports TOP_K and GET_ROWS. Record split logs, copied input names and byte counts with and without the expansion. If the targeted copy is absent or the candidate regresses those traces, omit it from the qualified configuration.

## Retirement

Record an equivalent upstream commit when available. Before removing G, compare its traversal and fallback behavior against that revision, run the lattice fixture and repeat the placement and transfer qualification above. Keep any downstream delta only where the upstream change leaves one of these cases uncovered.
