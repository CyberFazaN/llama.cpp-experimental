#include "sampling.h"
#include "llama.h"
#include "common.h"
#include "arg.h"
#include "log.h"

#include <algorithm>
#include <array>
#include <clocale>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <optional>
#include <random>
#include <unordered_map>

static bool same_copied_candidates(common_sampler * src, common_sampler * dst) {
    const auto * a = common_sampler_get_candidates(src, false);
    const auto * b = common_sampler_get_candidates(dst, false);
    return a->data && b->data && a->data != b->data && a->size == b->size && a->selected == b->selected && a->sorted == b->sorted &&
            std::equal(a->data, a->data + a->size, b->data, [](const auto & x, const auto & y) {
                return x.id == y.id && x.logit == y.logit && x.p == y.p;
            });
}

static bool test_sampler_replay_case(llama_model * model, llama_context * ctx, const std::array<llama_token, 4> & tokens, bool mask) {
    const auto [strong, medium, weak, rare] = tokens;
    common_params_sampling sampling;
    sampling.seed     = 18;
    sampling.temp     = 1.0f;
    sampling.samplers = { COMMON_SAMPLER_TYPE_TOP_K, COMMON_SAMPLER_TYPE_TEMPERATURE };
    sampling.top_k    = tokens.size();
    if (mask) {
        sampling.grammar = { COMMON_GRAMMAR_TYPE_USER, "root ::= <[" + std::to_string(strong) + "," +
            std::to_string(weak) + "," + std::to_string(rare) + "]>+" };
    }

    common_sampler_ptr reference(common_sampler_init(model, sampling));
    common_sampler_ptr sampler(common_sampler_init(model, sampling));
    common_sampler_ptr rewound(common_sampler_init(model, sampling));
    if (!reference || !sampler || !rewound) {
        return false;
    }

    common_sampler_accept(reference.get(), strong, false);
    common_sampler_sample(reference.get(), ctx, -1);
    common_sampler_restore_for_replay(reference.get(), sampler.get());
    if (!same_copied_candidates(reference.get(), sampler.get()) || common_sampler_last(sampler.get()) != strong) {
        return false;
    }
    if (common_sampler_sample(sampler.get(), ctx, -1) != common_sampler_sample(reference.get(), ctx, -1) ||
            !same_copied_candidates(reference.get(), sampler.get())) {
        return false;
    }

    bool check_rewound = false;
    bool rewound_diverged = false;
    bool mixed_accepted = false;
    bool mixed_rejected = false;
    int rare_rejections = 0;

    for (int trial = 0; trial < 96; ++trial) {
        const bool all_accept = trial % 3 == 0;
        const llama_token probe = trial % 3 == 1 ? rare : medium;
        llama_tokens draft = { strong };
        std::vector<std::vector<llama_token_data>> draft_q = { { { strong, 0.0f, 0.25f }, { rare, 0.0f, 0.75f } } };
        if (!all_accept) {
            draft.push_back(probe);
            draft_q.push_back({ { probe, 0.0f, 1.0f } });
        }
        const std::vector<int> idxs(draft.size() + 1, -1);
        const auto verify = [&](common_sampler * smpl) {
            return common_sampler_sample_and_accept_n_rejection(smpl, ctx, idxs, draft, draft_q);
        };

        common_sampler_ptr before(common_sampler_clone(reference.get()));
        const auto accepted = verify(sampler.get());
        if (check_rewound) {
            rewound_diverged |= verify(rewound.get()) != accepted;
        }

        const bool partial = accepted.size() < idxs.size();
        if (accepted.size() < 2 || accepted.front() != strong || (all_accept && partial) ||
                (mask && !all_accept && probe == medium && (!partial || accepted.back() == medium))) {
            return false;
        }
        if (!all_accept && probe == medium) {
            mixed_accepted |= !partial;
            mixed_rejected |= partial;
        }
        if (partial && probe == rare) {
            ++rare_rejections;
        }

        if (partial) {
            common_sampler_restore_for_replay(before.get(), sampler.get());
            common_sampler_copy(before.get(), rewound.get());
            if (!same_copied_candidates(reference.get(), sampler.get()) ||
                !same_copied_candidates(reference.get(), rewound.get()) ||
                common_sampler_last(sampler.get()) != common_sampler_last(reference.get()) ||
                verify(rewound.get()) != accepted) {
                return false;
            }
            common_sampler_copy(before.get(), rewound.get());
        }

        // The reference keeps its verifier draws and has the same history and ordinary sampling calls after replay.
        if (verify(reference.get()) != accepted) {
            return false;
        }
        if (partial) {
            for (const llama_token id : accepted) {
                common_sampler_sample(sampler.get(), ctx, -1);
                common_sampler_accept(sampler.get(), id, true);
                common_sampler_sample(rewound.get(), ctx, -1);
                common_sampler_accept(rewound.get(), id, true);
            }

            const llama_token bonus = common_sampler_sample(reference.get(), ctx, -1);
            if (common_sampler_sample(sampler.get(), ctx, -1) != bonus || common_sampler_sample(rewound.get(), ctx, -1) != bonus) {
                return false;
            }
            common_sampler_accept(reference.get(), bonus, true);
            common_sampler_accept(sampler.get(), bonus, true);
            common_sampler_accept(rewound.get(), bonus, true);
        }
        check_rewound = partial;
    }

    return rare_rejections >= 30 && mixed_rejected && (mask || mixed_accepted) && rewound_diverged;
}

static bool test_sampler_replay(llama_model * model, llama_context * ctx, const llama_vocab * vocab, int n_vocab) {
    std::array<llama_token, 4> tokens;
    size_t n_tokens = 0;
    for (llama_token id = 0; id < n_vocab && n_tokens < tokens.size(); ++id) {
        if (!llama_vocab_is_control(vocab, id) && !llama_vocab_is_eog(vocab, id)) {
            tokens[n_tokens++] = id;
        }
    }
    if (n_tokens != tokens.size()) {
        return false;
    }

    // Keep every verification and replay on the same logits with two strong residual alternatives.
    float * logits = llama_get_logits_ith(ctx, -1);
    std::fill_n(logits, n_vocab, -INFINITY);
    logits[tokens[0]] = 1.5f;
    logits[tokens[1]] = 1.0f;
    logits[tokens[2]] = 0.5f;
    logits[tokens[3]] = -12.0f;

    for (const bool mask : { false, true }) {
        if (!test_sampler_replay_case(model, ctx, tokens, mask)) {
            LOG_ERR("sampler replay verification failed (grammar mask = %d)\n", mask);
            return false;
        }
    }
    return true;
}

// Tests that common_sampler_sample_and_accept_n_rejection preserves the target
// distribution regardless of what the draft distribution Q looks like.

static int test_speculative_rejection_sampling(common_params & params, int n_trials) {
    params.sampling.backend_sampling = false;
    auto llama_init = common_init_from_params(params);

    auto * model_tgt = llama_init->model();
    auto * ctx_tgt   = llama_init->context();
    if (!model_tgt || !ctx_tgt) {
        LOG_ERR("failed to initialize target model and context\n");
        return 1;
    }

    const llama_tokens prompt = { 1, 2, 3, 1, 2 };

    // Process the prompt with the target model to get its true distribution for
    // the position right after the prompt.
    common_batch batch = common_batch_get_one(ctx_tgt, prompt);
    if (llama_process(ctx_tgt, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
        LOG_ERR("failed to decode the test prompt\n");
        return 1;
    }

    common_params_sampling sampling;
    sampling.seed     = 18;
    sampling.samplers = { COMMON_SAMPLER_TYPE_TEMPERATURE };
    sampling.temp     = 1.0f;

    // Initialize the sampler for the target model.
    common_sampler_ptr smpl(common_sampler_init(model_tgt, sampling));
    if (!smpl) {
        LOG_ERR("failed to initialize target sampler\n");
        return 1;
    }

    // Sample once so the sampler chain runs and populates cur_p. We don't need
    // the returned token id itself so the return value is ignored.
    common_sampler_sample(smpl.get(), ctx_tgt, -1);

    // Get the target candidates distribution in sorted order.
    const llama_token_data_array * dist_tgt = common_sampler_get_candidates(smpl.get(), true);

    // Clone smpl before the trial loop starts. We need the dist_tgt pointer to stay valid.
    common_sampler_ptr smpl_verify(common_sampler_clone(smpl.get()));
    if (!smpl_verify) {
        LOG_ERR("failed to clone target sampler\n");
        return 1;
    }

    const llama_vocab * vocab = llama_model_get_vocab(model_tgt);
    const int n_vocab = llama_vocab_n_tokens(vocab);

    std::mt19937 rng(18);
    std::uniform_real_distribution<float> uni(0.0f, 1.0f);

    std::unordered_map<llama_token, int> token_counts;

    std::vector<llama_token_data> q(n_vocab);
    for (int i = 0; i < n_vocab; ++i) {
        q[i].id = i;
        q[i].logit = 0.0f;
    }

    for (int trial = 0; trial < n_trials; ++trial) {
        float q_sum = 0.0f;

        for (auto & td : q) {
            td.p = uni(rng);
            q_sum += td.p;
        }

        const float inv_sum = 1.0f / q_sum;
        for (auto & td : q) {
            td.p *= inv_sum;
        }

        float u = uni(rng);

        // Fallback to the last bucket to absorb residual probability from FP precision loss
        llama_token draft_tok = q.back().id;
        for (const auto & e : q) {
            u -= e.p;
            if (u <= 0.0f) {
                draft_tok = e.id;
                break;
            }
        }

        // Both indices reuse the prompt's last output logits. The second entry
        // is the bonus draw slot; it is always stale and its result is ignored.
        const llama_tokens draft = { draft_tok };
        const std::vector<std::vector<llama_token_data>> draft_q = { q };
        const std::vector<int> idxs = { -1, -1 };

        const std::vector<llama_token> result =
            common_sampler_sample_and_accept_n_rejection(smpl_verify.get(), ctx_tgt, idxs, draft, draft_q, false);

        token_counts[result[0]]++;
    }

    LOG("\n");
    LOG("Empirical vs target distribution after %d trials:\n", n_trials);

    bool   ok      = true;
    size_t covered = 0;

    auto get_count_for = [&](llama_token id) -> int {
        const auto it = token_counts.find(id);
        return it != token_counts.end() ? it->second : 0;
    };

    // Iterate over the target distribution
    for (size_t i = 0; i < dist_tgt->size; ++i) {
        const llama_token id  = dist_tgt->data[i].id;
        const float       p_t = dist_tgt->data[i].p;

        const int   count = get_count_for(id);
        const float p_e   = (float) count / n_trials;
        const float diff  = std::fabs(p_t - p_e);

        // We only deal with ids in dist_tgt, and if each trial result was one
        // of dist_tgt's candidates then covered ends up equal to the number of
        // trials. If not this inconsistency tells us how many trials produced
        // a token outside of the target's distribution.
        covered += count;

        const float standard_error = std::sqrt(p_t * (1.0f - p_t) / n_trials);
        const float tolerance      = 6.0f * standard_error;

        LOG("token %3d : target = %f, empirical = %f, diff = %f, tol = %f\n", id, p_t, p_e, diff, tolerance);

        if (diff > tolerance) {
            LOG_ERR("token %d: empirical probability %f too far from target %f (diff %f > tol %f)\n",
                    id, p_e, p_t, diff, tolerance);
            ok = false;
        }
    }

    if (covered != (size_t) n_trials) {
        LOG_ERR("%zu of %d trials produced a token outside dist_tgt's candidates\n",
                (size_t) n_trials - covered, n_trials);
        ok = false;
    }

    if (!test_sampler_replay(model_tgt, ctx_tgt, vocab, n_vocab)) {
        ok = false;
    }

    if (!ok) {
        return 1;
    }

    return 0;
}

struct parsed_args {
    int n_trials;
    std::vector<char *> argv;
};

static std::optional<parsed_args> parse_n_trials_arg(int argc, char ** argv, int default_n_trials) {
    parsed_args result;
    result.n_trials = default_n_trials;
    result.argv.push_back(argv[0]);

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--n-trials") == 0) {
            if (i + 1 >= argc) {
                LOG_ERR("%s: --n-trials requires a number argument\n", __func__);
                return std::nullopt;
            }
            int value = std::atoi(argv[i + 1]);
            if (value <= 0) {
                LOG_ERR("%s: --n-trials requires a positive number argument\n", __func__);
                return std::nullopt;
            }
            result.n_trials = value;
            i++;
        } else {
            result.argv.push_back(argv[i]);
        }
    }
    result.argv.push_back(nullptr);

    return result;
}

int main(int argc, char ** argv) {
    std::setlocale(LC_NUMERIC, "C");

    common_params params;
    params.n_ctx = 256;

    common_init();

    auto parsed = parse_n_trials_arg(argc, argv, 5000);
    if (!parsed) {
        return 1;
    }
    const int fargc = (int) parsed->argv.size() - 1;

    if (!common_params_parse(fargc, parsed->argv.data(), params, LLAMA_EXAMPLE_COMMON)) {
        return 1;
    }

    LOG("Using target model '%s'\n", params.model.path.c_str());

    llama_backend_init();

    const int result = test_speculative_rejection_sampling(params, parsed->n_trials);
    if (result == 0) {
        LOG("\nAll tests passed.\n");
    } else {
        LOG("\nSome tests failed.\n");
    }

    llama_backend_free();
    return result;
}
