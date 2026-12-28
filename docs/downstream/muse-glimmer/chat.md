# Muse Glimmer chat protocol

The downstream branch is `muse/chat`. It is independent of the cache, sampling and backend packages. The reviewed implementation still needs build and runtime qualification. [Pinned llama.cpp baseline](https://github.com/ggml-org/llama.cpp/commit/6a1e889f728c662bff50916d71152465b059c69f)

## Provenance

The SHA-256 fingerprints identify the complete upstream pull request diffs reviewed against the baseline. The commits below adapt those proposals to the pinned source.

| Change and credit | Upstream base and exact revisions | SHA-256 |
| --- | --- | --- |
| Response schema in the prompt, shear99 | Base `29bf7a1b237341063bd14b40b3b372eeec218c2c`. [Initial 841ebe86f06eebda9928c07fa803e8b888a2414e](https://github.com/ggml-org/llama.cpp/commit/841ebe86f06eebda9928c07fa803e8b888a2414e), [revised 3a675380599a794a2e1d1fc36f1007e63d67844a](https://github.com/ggml-org/llama.cpp/commit/3a675380599a794a2e1d1fc36f1007e63d67844a), [PR #35795](https://github.com/ggml-org/llama.cpp/pull/35795) | `f7877c1f035b319f4b82bbe2262d7f2f6af0c72554326730b777d20913ef9132` |
| No-call generation, nuclearfalcon | Base `cbaade73f34790b5c1df0127cb878bc1bc81e974`. [94b62abbc74594b9c08f7b9f21e1d5efe5b08490](https://github.com/ggml-org/llama.cpp/commit/94b62abbc74594b9c08f7b9f21e1d5efe5b08490), [PR #35191](https://github.com/ggml-org/llama.cpp/pull/35191) | `3bcbf84bc22d74468087c41570d19f3b27d6c4df0ea027c8b38f19fff1fb1ac4` |
| Bare recipient report and recovery proposal, PieBru | Base `0376b39f91ade6d482b3a863771cb18114c6fa9e`. [e982773fa9a274a851527506793eac438be39747](https://github.com/ggml-org/llama.cpp/commit/e982773fa9a274a851527506793eac438be39747), [PR #35889](https://github.com/ggml-org/llama.cpp/pull/35889) | `8108724362b3ff76527d36e5ab1b82882909b9d79707612a6c6a390c9d20c624` |

aldehir reviewed the schema predicate and approved the revised schema context. The baseline already includes token-aware Muse boundaries, reasoning effort capabilities and JSON-first union argument parsing. Open reports of broken calls and CUDA-backed server parse failures motivated checking the no-call and active-tool paths separately. [Schema review](https://github.com/ggml-org/llama.cpp/pull/35795#pullrequestreview-6499521730), [approval](https://github.com/ggml-org/llama.cpp/pull/35795#pullrequestreview-6502658911), [#35283](https://github.com/ggml-org/llama.cpp/pull/35283), [#35332](https://github.com/ggml-org/llama.cpp/pull/35332), [#35590](https://github.com/ggml-org/llama.cpp/pull/35590), [#35250](https://github.com/ggml-org/llama.cpp/issues/35250), [#35402](https://github.com/ggml-org/llama.cpp/issues/35402)

## Downstream behavior

- `f7a55f3410eec3642209fb5c6ac4b3d7fde12de9` supplies the response schema as an object in the renderer's additional context. The Glimmer 1.5 template serializes and escapes it. For schema requests, the additional context takes precedence over a conflicting template argument. The schema branch continues to use the dialect's native JSON grammar.
- `a00ee2cd4d862a713e3152024a2facfd3338c929` installs an eager default grammar for parsed no-call turns. It generates an optional self message followed by one final answer. The grammar uses the explicit `no-call-turn` rule while the reader also recognizes historical commentary and repeated asides. An explicit caller grammar takes precedence over the new default. The branch uses the baseline ATEM implementation for callable tools.
- `6472440e1e06b9ac601911b472f8320a98d30a5c` recognizes a single bare unknown recipient in the parsed no-call branch. It requires an ASCII identifier and an immediate message marker, compares full recipient names against reserved and declared names, and maps the bare body to content. End of input or a terminal EOT can close the body. An EOM can also introduce one ordinary final message, whose body is appended in order. Embedded control tokens and ATEM markup fail recovery. Literal display text and escaped marker spellings remain content. Recovery is outside the generation language because its recipient exclusions rely on PEG lookahead.

The reader can stream a valid plain-content prefix after a complete unknown header. If the rest of the turn later proves malformed, it rejects that suffix and any plain-content prefix already sent remains visible. Recovery emits zero invocation or reasoning deltas. The shared lenient parser can finish a truncated header as an empty message. An incomplete header cannot commit a recovery payload. Definite parse failures follow the existing error path.

## Validation and retirement

The source review traced request normalization, template-context precedence, generation prompt prefill, arena reachability and content mapping. The upstream diff fingerprints, branch ancestry, changed paths and modes, Git whitespace and object connectivity, and Python fixture syntax were checked locally. Configuration, compilation, fixtures, model inference and DFlash2 replay are pending.

| Change | Fixture and retirement gate |
| --- | --- |
| Schema in prompt | The `test-chat` render fixture and `test_apply_muse_response_format` cover an absent and empty schema, a distinct nested key, template escaping, argument precedence and continuation. Retire this commit once upstream shows the same schema and preserves those cases. Qualify an actual structured completion with required fields, arrays, and invalid value rejection by grammar. |
| No-call generation | `test-chat` compiles the emitted grammar and exercises final-only and single-self answers, a prior tool turn, tools disabled, forbidden recipient and repeated-turn cases, caller grammar, content-only mode and forced pure content. Existing Spark commentary tests and the repeated-aside fixture check PEG and GBNF independently. Retire this commit once upstream enforces the same default generation language without losing historical parse behavior or caller grammar precedence. |
| Bare recipient recovery | The Glimmer 1.5 stream fixtures check UTF-8 content, exact names and prefix collisions, escaped marker text, EOM followed by a final, and end of input or EOT. `test-chat-peg-parser` covers malformed headers and suffixes, truncated input, controls, ATEM boundaries, disabled declared names and active tool and schema modes. `test_muse_bare_recipient_with_custom_grammar` checks content and finish reason through the streamed and non-streamed server paths. Retire this commit once upstream passes these recovery and rejection fixtures with the supported Glimmer 1.0, Glimmer 1.5 and Spark paths. Repeat native replay with tools withdrawn, stream and non-stream, and DFlash2 on and off before claiming qualification. |

Review each replacement on the pinned protocol cases. A schema-only upstream change is sufficient to retire the prompt rendering commit on its own.
