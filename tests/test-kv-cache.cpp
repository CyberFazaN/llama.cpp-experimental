#include "llama-cpp.h"
#include "llama-kv-cache.h"
#include "llama-kv-cache-iswa.h"
#include "llama-memory-hybrid-iswa.h"
#include "llama-cparams.h"
#include "llama-model.h"

#include <algorithm>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

static void init_model(llama_model & model, uint32_t n_layer) {
    model.hparams = {};
    model.hparams.n_layer_all = n_layer;
    model.hparams.n_embd_head_k_full = 4;
    model.hparams.n_embd_head_v_full = 4;
    model.hparams.n_head_arr.fill(1);
    model.hparams.n_head_kv_arr.fill(1);
    std::iota(model.hparams.kv_source_impl.begin(), model.hparams.kv_source_impl.end(), 0);
    model.layers.resize(n_layer);
}

static void init_swa_model(llama_model & model) {
    init_model(model, 4);
    auto & hp = model.hparams;
    hp.swa_type = LLAMA_SWA_TYPE_STANDARD;
    hp.n_swa = 128;
    hp.n_embd_head_k_full = hp.n_embd_head_v_full = 128;
    hp.n_embd_head_k_swa = hp.n_embd_head_v_swa = 64;
    hp.is_swa_impl[0] = hp.is_swa_impl[2] = true;
    model.attn_rot = false;
}

static void test_swa_storage() {
    std::unique_ptr<llama_model> model(llama_model_create(LLM_ARCH_MUSE_GLIMMER, llama_model_default_params()));
    init_swa_model(*model);

    llama_cparams cparams = {};
    cparams.n_ctx_seq = 1024;
    cparams.n_ubatch = 16;
    cparams.n_seq_max = 1;
    cparams.flash_attn = true;

    llama_memory_params mem = {};
    mem.type_k = GGML_TYPE_Q4_1;
    mem.type_v = GGML_TYPE_Q8_0;
    mem.type_k_swa = GGML_TYPE_F16;
    mem.type_v_swa = GGML_TYPE_Q8_0;
    auto create = [&](bool no_alloc) {
        mem.no_alloc = no_alloc;
        return std::unique_ptr<llama_memory_i>(model->create_memory(mem, cparams));
    };

    auto cache_k = create(false);
    mem.type_k_swa = GGML_TYPE_Q4_1;
    mem.type_v_swa = GGML_TYPE_F16;
    auto cache_v = create(false);
    auto estimate = create(true);

    const auto check = [](const llama_memory_i & memory, ggml_type k, ggml_type v) {
        const auto & cache = dynamic_cast<const llama_kv_cache_iswa &>(memory);
        const auto * base = cache.get_base();
        const auto * swa = cache.get_swa();

        GGML_ASSERT(base->get_size() == 1024 && swa->get_size() == 256);
        GGML_ASSERT(base->get_layer_ids() == std::vector<uint32_t>({1, 3}));
        GGML_ASSERT(swa->get_layer_ids() == std::vector<uint32_t>({0, 2}));
        size_t bytes = 0;
        for (const auto * group : {base, swa}) {
            for (const uint32_t il : group->get_layer_ids()) {
                const auto * k_storage = group->get_k_storage(il);
                const auto * v_storage = group->get_v_storage(il);
                GGML_ASSERT(k_storage->type == (group == swa ? k : GGML_TYPE_Q4_1));
                GGML_ASSERT(v_storage->type == (group == swa ? v : GGML_TYPE_Q8_0));

                const size_t row = ggml_row_size(k_storage->type, k_storage->ne[0]) +
                                   ggml_row_size(v_storage->type, v_storage->ne[0]);
                bytes += row * group->get_size() * group->get_n_stream();
            }
        }

        GGML_ASSERT(memory.memory_breakdown().at(ggml_backend_cpu_buffer_type()) == bytes);
    };
    check(*cache_k, GGML_TYPE_F16, GGML_TYPE_Q8_0);
    check(*cache_v, GGML_TYPE_Q4_1, GGML_TYPE_F16);
    check(*estimate, GGML_TYPE_Q4_1, GGML_TYPE_F16);
    GGML_ASSERT(cache_v->memory_breakdown() == estimate->memory_breakdown());

    mem.type_v = GGML_TYPE_Q4_1;
    mem.type_k_swa = GGML_TYPE_F16;
    mem.type_v_swa = GGML_TYPE_F16;
    auto priority = create(false);
    const auto & priority_cache = dynamic_cast<const llama_kv_cache_iswa &>(*priority);
    GGML_ASSERT(priority_cache.get_base()->type_k() == GGML_TYPE_Q4_1);
    GGML_ASSERT(priority_cache.get_base()->type_v() == GGML_TYPE_Q4_1);
    GGML_ASSERT(priority_cache.get_swa()->type_k() == GGML_TYPE_F16);
    GGML_ASSERT(priority_cache.get_swa()->type_v() == GGML_TYPE_F16);

    const auto & owner = dynamic_cast<const llama_kv_cache_iswa &>(*cache_k);
    // Both groups must match their owner even when only one context requests a split.
    for (const bool split_borrower : {false, true}) {
        bool refused = false;
        try {
            llama_kv_cache_iswa shared(*model, true, GGML_TYPE_Q4_1, GGML_TYPE_Q8_0,
                    GGML_TYPE_Q4_1, split_borrower ? GGML_TYPE_F16 : GGML_TYPE_Q8_0,
                    false, false, false, false, 1024, 1, 16, cache_k.get(), nullptr,
                    nullptr, [](int32_t il) { return il; });
        } catch (const std::runtime_error & err) {
            refused = std::string(err.what()).find("requested shared KV types") != std::string::npos;
        }
        GGML_ASSERT(refused);
        GGML_ASSERT(owner.get_swa()->get_k_storage(0)->type == GGML_TYPE_F16);
    }

    llama_kv_cache_iswa shared(*model, true, GGML_TYPE_Q4_1, GGML_TYPE_Q8_0, GGML_TYPE_F16, GGML_TYPE_Q8_0,
            false, false, false, false, 1024, 1, 16, cache_k.get(), nullptr, nullptr, [](int32_t il) { return il; });
    GGML_ASSERT(shared.get_base()->get_k_storage(1) == owner.get_base()->get_k_storage(1));
    GGML_ASSERT(shared.get_swa()->get_v_storage(0) == owner.get_swa()->get_v_storage(0));

    // A window-only model still creates the base object, which has no layer storage.
    model->hparams.is_swa_impl[1] = model->hparams.is_swa_impl[3] = true;
    auto window = create(true);
    GGML_ASSERT(dynamic_cast<llama_kv_cache_iswa &>(*window).get_base()->get_layer_ids().empty());

    // A nominal window can also use one ordinary cache, or have no allocated SWA layers in this context.
    llama_swa_cache_layout layout;
    mem.swa_layout = &layout;
    GGML_ASSERT(model->create_memory(mem, cparams) == nullptr);
    GGML_ASSERT(layout.base.empty() && layout.swa.size() == 4);
    std::unique_ptr<llama_model> hybrid(llama_model_create(LLM_ARCH_LFM2, llama_model_default_params()));
    init_swa_model(*hybrid);
    hybrid->hparams.causal_attn = true;
    hybrid->hparams.is_recr_impl[0] = true;
    layout = {};
    GGML_ASSERT(hybrid->create_memory(mem, cparams) == nullptr);
    GGML_ASSERT(layout.base.size() == 2 && layout.swa == std::vector<uint32_t>({2}));

    std::unique_ptr<llama_model> moshi(llama_model_create(LLM_ARCH_MOSHI, llama_model_default_params()));
    init_swa_model(*moshi);
    layout = {};
    GGML_ASSERT(moshi->create_memory(mem, cparams) == nullptr);
    GGML_ASSERT(layout.base.empty() && layout.swa.empty());
}

static void test_swa_validation(std::string & errors) {
    auto reject = [&](llama_model & model, const llama_context_params & params, const char * reason) {
        errors.clear();
        llama_context_ptr ctx(llama_init_from_model(&model, params));
        GGML_ASSERT(!ctx);
        GGML_ASSERT(errors.find(reason) != std::string::npos);
    };

    std::unique_ptr<llama_model> muse(llama_model_create(LLM_ARCH_MUSE_GLIMMER, llama_model_default_params()));
    init_swa_model(*muse);
    auto params = llama_context_default_params();
    params.type_k_swa = static_cast<ggml_type>(GGML_TYPE_COUNT + 1);
    reject(*muse, params, "invalid SWA K cache type");
    params.type_k_swa = GGML_TYPE_F16;
    params.type_v_swa = GGML_TYPE_Q8_0;
    params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    reject(*muse, params, "quantized V cache requires flash_attn");

    muse->hparams.n_embd_head_k_swa = 48;
    params.type_k_swa = GGML_TYPE_Q4_1;
    params.type_v_swa = GGML_TYPE_F16;
    reject(*muse, params, "does not divide head");

    for (const auto arch : {LLM_ARCH_DEEPSEEK4, LLM_ARCH_GLM_LOOP}) {
        std::unique_ptr<llama_model> model(llama_model_create(arch, llama_model_default_params()));
        init_swa_model(*model);
        model->hparams.dsv4_compress_ratios[0] = 4;
        params.type_k_swa = params.type_v_swa = GGML_TYPE_F32;
        reject(*model, params, "concatenates the base and SWA KV tensors");
    }

    std::unique_ptr<llama_model> dflash(llama_model_create(LLM_ARCH_DFLASH, llama_model_default_params()));
    init_swa_model(*dflash);
    params.type_k_swa = params.type_v_swa = GGML_TYPE_F8_E4M3;
    reject(*dflash, params, "FP8 cache is not supported for architecture");
}

int main() {
    for (int bit = 0; bit < 64; ++bit) {
        GGML_ASSERT(ctz64(uint64_t{1} << bit) == bit);
        GGML_ASSERT(ctz64(UINT64_MAX << bit) == bit);
    }

    {
        llama_kv_cells cells;
        cells.resize(128);
        auto add = [&](uint32_t i, llama_pos pos, llama_seq_id seq) {
            cells.pos_set(i, pos);
            cells.seq_add(i, seq);
        };

        add(70, 10, 0);
        cells.seq_add(70, 1);
        add(71, 11, 0);
        add( 2, 12, 0);
        add( 5, 10, 1);
        add( 4, 12, 1);

        std::vector<int32_t> rows(5*5);
        cells.get_seq_cells({ {{0}, -1}, {{1}, -1}, {{0}, 11}, {{2}, -1}, {{0, 1}, -1} }, rows.data(), 5);
        const std::vector<int32_t> expected = {
            70, 71,  2, -1, -1,
             5, 70,  4, -1, -1,
            71,  2, -1, -1, -1,
            -1, -1, -1, -1, -1,
             2,  4,  5, 70, 71,
        };
        GGML_ASSERT(rows == expected);
    }

    llama_backend_init();

    test_swa_storage();

    {
        std::string errors;
        llama_log_set([](ggml_log_level level, const char * text, void * user_data) {
            if (level == GGML_LOG_LEVEL_ERROR) {
                *static_cast<std::string *>(user_data) += text;
            }
        }, &errors);

        for (llm_arch arch : { LLM_ARCH_DEEPSEEK2, LLM_ARCH_DEEPSEEK32, LLM_ARCH_DEEPSEEK4,
                LLM_ARCH_DEEPSEEK41, LLM_ARCH_GLM_DSA, LLM_ARCH_GLM_LOOP, LLM_ARCH_GLM5_NEXT, LLM_ARCH_DOTS3NOTE,
                LLM_ARCH_MISTRAL_LARGE4, LLM_ARCH_HY_V4, LLM_ARCH_MINIMAX_M3, LLM_ARCH_QWEN4EXP,
                LLM_ARCH_DFLASH }) {
            std::unique_ptr<llama_model> model(llama_model_create(arch, llama_model_default_params()));
            init_model(*model, 1);
            if (arch == LLM_ARCH_DEEPSEEK2) {
                model->hparams.n_embd_head_k_mla_impl = 4;
                model->hparams.n_embd_head_v_mla_impl = 4;
            }

            for (ggml_type type_k : { GGML_TYPE_F16, GGML_TYPE_F8_E4M3 }) {
                for (ggml_type type_v : { GGML_TYPE_F16, GGML_TYPE_F8_E4M3 }) {
                    if (type_k == GGML_TYPE_F16 && type_v == GGML_TYPE_F16) {
                        continue;
                    }
                    auto params = llama_context_default_params();
                    params.type_k = type_k;
                    params.type_v = type_v;
                    errors.clear();
                    llama_context * ctx = llama_init_from_model(model.get(), params);
                    GGML_ASSERT(ctx == nullptr);
                    if (type_k == type_v || (!model->hparams.is_mla() && arch != LLM_ARCH_DEEPSEEK4 && arch != LLM_ARCH_DEEPSEEK41)) {
                        GGML_ASSERT(errors.find("FP8 cache is not supported for architecture") != std::string::npos);
                    } else {
                        GGML_ASSERT(errors.find("model does not support different K") != std::string::npos);
                    }
                }
            }
        }

        test_swa_validation(errors);
        llama_log_set(nullptr, nullptr);
    }

    {
        std::unique_ptr<llama_model> target(llama_model_create(LLM_ARCH_GEMMA4, llama_model_default_params()));
        std::unique_ptr<llama_model> assistant(llama_model_create(LLM_ARCH_GEMMA4_ASSISTANT, llama_model_default_params()));
        init_model(*target, 3);
        init_model(*assistant, 2);

        ggml_context_ptr ctx(ggml_init({ 4096, nullptr, false }));
        target->layers[2].k_cache_s = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 1);
        target->layers[2].v_cache_s = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 1);
        assistant->layers[0].k_cache_s = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 1);
        assistant->layers[0].v_cache_s = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 1);
        assistant->layers[1].k_cache_s = assistant->layers[0].k_cache_s;
        assistant->layers[1].v_cache_s = assistant->layers[0].v_cache_s;
        *static_cast<float *>(target->layers[2].k_cache_s->data) = 0.5f;
        *static_cast<float *>(target->layers[2].v_cache_s->data) = 0.25f;
        *static_cast<float *>(assistant->layers[0].k_cache_s->data) = 2.0f;
        *static_cast<float *>(assistant->layers[0].v_cache_s->data) = 4.0f;

        for (ggml_type type_k : { GGML_TYPE_F16, GGML_TYPE_F8_E4M3 }) {
            for (ggml_type type_v : { GGML_TYPE_F16, GGML_TYPE_F8_E4M3 }) {
                llama_kv_cache source(*target, false, target->hparams, type_k, type_v,
                        false, false, true, 32, 1, 0, LLAMA_SWA_TYPE_NONE, nullptr, nullptr,
                        [](uint32_t il) { return il == 0 ? 2 : -1; }, nullptr);
                llama_kv_cache shared(*assistant, false, assistant->hparams, type_k, type_v,
                        false, false, true, 32, 1, 0, LLAMA_SWA_TYPE_NONE, &source, nullptr, nullptr,
                        [](int32_t il) { return il == 0 ? 2 : 1; });

                GGML_ASSERT(source.get_k_scale(2) == (type_k == GGML_TYPE_F8_E4M3 ? target->layers[2].k_cache_s : nullptr));
                GGML_ASSERT(source.get_v_scale(2) == (type_v == GGML_TYPE_F8_E4M3 ? target->layers[2].v_cache_s : nullptr));
                GGML_ASSERT(source.get_k_scale(0) == source.get_k_scale(2));
                GGML_ASSERT(source.get_v_scale(0) == source.get_v_scale(2));
                GGML_ASSERT(shared.get_k_storage(0) == source.get_k_storage(2));
                GGML_ASSERT(shared.get_k_scale(0) == source.get_k_scale(2));
                GGML_ASSERT(shared.get_v_scale(0) == source.get_v_scale(2));
                GGML_ASSERT(shared.get_k_scale(1) == nullptr);
                GGML_ASSERT(shared.get_v_scale(1) == nullptr);
            }
        }
    }

    // seq_rm removes [p0, p1) of one sequence, a negative bound is open
    {
        std::unique_ptr<llama_model> model(llama_model_create(LLM_ARCH_LLAMA, llama_model_default_params()));
        init_model(*model, 1);

        llama_kv_cache kv(*model, false, model->hparams, GGML_TYPE_F16, GGML_TYPE_F16,
                false, false, true, 32, 2, 0, LLAMA_SWA_TYPE_NONE, nullptr, nullptr, nullptr, nullptr);

        // returns the first cell that takes the tokens
        auto add = [&](llama_seq_id seq_id, llama_pos p0, uint32_t n) {
            std::vector<llama_token>    token(n, 1);
            std::vector<llama_pos>      pos(n);
            std::vector<int32_t>        n_seq_id(n, 1);
            std::vector<llama_seq_id *> seq_ids(n, &seq_id);
            std::iota(pos.begin(), pos.end(), p0);

            llama_ubatch ubatch = {};
            ubatch.n_tokens     = n;
            ubatch.n_seq_tokens = n;
            ubatch.n_seqs       = 1;
            ubatch.n_seqs_unq   = 1;
            ubatch.n_pos        = 1;
            ubatch.token        = token.data();
            ubatch.pos          = pos.data();
            ubatch.n_seq_id     = n_seq_id.data();
            ubatch.seq_id       = seq_ids.data();
            ubatch.seq_id_unq   = &seq_id;

            const auto sinfo = kv.find_slot(ubatch, false);
            GGML_ASSERT(!sinfo.empty());
            kv.apply_ubatch(sinfo, ubatch);

            return sinfo.head();
        };

        GGML_ASSERT(add(0, 0, 8) == 0);
        GGML_ASSERT(add(1, 0, 4) == 8);

        // the tail of sequence 0, the other sequence keeps its cells
        GGML_ASSERT(kv.seq_rm(0, 5, -1));
        GGML_ASSERT(kv.seq_pos_min(0) == 0 && kv.seq_pos_max(0) == 4);
        GGML_ASSERT(kv.seq_pos_min(1) == 0 && kv.seq_pos_max(1) == 3);

        // the next tokens go to the lowest freed cell
        GGML_ASSERT(add(0, 5, 2) == 5);

        // p1 is not part of the range
        GGML_ASSERT(kv.seq_rm(0, -1, 2));
        GGML_ASSERT(kv.seq_pos_min(0) == 2 && kv.seq_pos_max(0) == 6);
        GGML_ASSERT(kv.seq_rm(0, 6, 6));
        GGML_ASSERT(kv.seq_pos_max(0) == 6);

        // freed cells are taken in cell order, so a higher position can sit in a lower cell
        GGML_ASSERT(add(0, 7, 3) == 0);
        GGML_ASSERT(kv.seq_rm(0, 6, -1));
        GGML_ASSERT(add(0, 6, 1) == 0);

        // a cell shared with another sequence stays for that sequence
        kv.seq_cp(0, 1, 5, -1);
        GGML_ASSERT(kv.seq_rm(0, 5, -1));
        GGML_ASSERT(kv.seq_pos_max(0) == 4 && kv.seq_pos_max(1) == 6);

        // every cell of a repeated position is removed
        add(0, 5, 1);
        add(0, 5, 1);
        GGML_ASSERT(kv.seq_rm(0, 5, 6));
        GGML_ASSERT(kv.seq_pos_max(0) == 4);
    }

    // SWA cells shared by several sequences (e.g. after seq_cp in a unified cache) must be reused once they
    // are masked for all of their sequences, otherwise they stay occupied forever
    // ref: https://github.com/ggml-org/llama.cpp/issues/32258
    {
        std::unique_ptr<llama_model> model(llama_model_create(LLM_ARCH_LLAMA, llama_model_default_params()));
        init_model(*model, 1);

        const uint32_t kv_size = 8;
        const uint32_t n_swa   = 4;

        llama_kv_cache kv(*model, false, model->hparams, GGML_TYPE_F16, GGML_TYPE_F16,
                false, false, true, kv_size, 2, n_swa, LLAMA_SWA_TYPE_STANDARD, nullptr, nullptr, nullptr, nullptr);
        GGML_ASSERT(kv.get_size() == kv_size);

        auto add = [&](llama_seq_id seq_id, llama_pos pos) {
            llama_token  token    = 0;
            int32_t      n_seq_id = 1;
            llama_seq_id seq_ids[1] = { seq_id };
            llama_seq_id * seq_id_ptr = seq_ids;
            int32_t      seq_idx[LLAMA_MAX_SEQ];
            int8_t       output   = 1;
            std::fill(seq_idx, seq_idx + LLAMA_MAX_SEQ, -1);
            seq_idx[seq_id] = 0;

            llama_ubatch ubatch = {};
            ubatch.b_equal_seqs = 1;
            ubatch.n_tokens     = 1;
            ubatch.n_seq_tokens = 1;
            ubatch.n_seqs       = 1;
            ubatch.n_seqs_unq   = 1;
            ubatch.n_pos        = 1;
            ubatch.token        = &token;
            ubatch.pos          = &pos;
            ubatch.n_seq_id     = &n_seq_id;
            ubatch.seq_id       = &seq_id_ptr;
            ubatch.seq_id_unq   = seq_ids;
            ubatch.seq_idx      = seq_idx;
            ubatch.output       = &output;

            const auto sinfo = kv.find_slot(ubatch, false);
            if (sinfo.empty()) {
                return false;
            }
            kv.apply_ubatch(sinfo, ubatch);
            return true;
        };

        // shared prefix [0, 1] of seq 0 and seq 1
        GGML_ASSERT(add(0, 0));
        GGML_ASSERT(add(0, 1));
        kv.seq_cp(0, 1, -1, -1);

        // fill the rest of the cache with tokens of each sequence that are still inside the window
        for (llama_pos pos = 2; pos < 5; ++pos) {
            GGML_ASSERT(add(0, pos));
            GGML_ASSERT(add(1, pos));
        }

        // the cache is full and only the shared cells are masked for both sequences
        for (llama_pos pos = 5; pos < 16; ++pos) {
            GGML_ASSERT(add(0, pos));
            GGML_ASSERT(add(1, pos));
            GGML_ASSERT(kv.seq_pos_max(0) == pos && kv.seq_pos_max(1) == pos);
            GGML_ASSERT(kv.seq_pos_min(0) == kv.seq_pos_min(1));
            GGML_ASSERT(kv.seq_pos_max(0) - kv.seq_pos_min(0) + 1 >= (llama_pos) n_swa);
        }
    }

    llama_backend_free();
    return 0;
}
