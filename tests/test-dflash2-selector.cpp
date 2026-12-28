#include "models/dflash2-selector.h"
#include "models/models.h"

#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <vector>

static constexpr int n_embd = 8;
static constexpr int n_vocab = 7;
static constexpr int rank = 2;
static constexpr int top_k = 2;
static constexpr int n_blocks = 2;

static void check_graph(const llm_graph_context & graph, int block_size) {
    const ggml_tensor * packed = graph.res->t_h_nextn;
    const ggml_tensor * logits = graph.res->t_logits;
    GGML_ASSERT(packed && packed->ne[0] == n_embd && packed->ne[1] == block_size * n_blocks);

    const ggml_tensor * anchor = packed->src[0];
    while (anchor->op == GGML_OP_CONCAT) {
        anchor = anchor->src[0];
    }
    GGML_ASSERT(anchor->op == GGML_OP_FILL);

    const ggml_tensor * candidates = nullptr;
    const ggml_tensor * unary_rows = nullptr;
    int logits_idx = -1;
    int candidates_idx = -1;
    int unary_rows_idx = -1;
    int unary_idx = -1;
    int gate_idx = -1;
    int anchor_idx = -1;
    const int n_nodes = ggml_graph_n_nodes(graph.gf);
    for (int i = 0; i < n_nodes; ++i) {
        const ggml_tensor * node = ggml_graph_node(graph.gf, i);
        if (node == logits) {
            logits_idx = i;
        } else if (node->op == GGML_OP_TOP_K) {
            GGML_ASSERT(!candidates && node->src[0] == logits);
            candidates = node;
            candidates_idx = i;
        } else if (node->op == GGML_OP_GET_ROWS && node->src[0]->op == GGML_OP_RESHAPE && node->src[0]->src[0] == logits) {
            GGML_ASSERT(!unary_rows && candidates && node->src[1] == candidates);
            unary_rows = node;
            unary_rows_idx = i;
        } else if (node->op == GGML_OP_RESHAPE && node->src[0] == unary_rows) {
            unary_idx = i;
        } else if (node->op == GGML_OP_MUL_MAT && node->src[0] == graph.model.dflash_selector_hidden) {
            GGML_ASSERT(node->src[1] == graph.res->t_embd);
            gate_idx = i;
        } else if (node == anchor) {
            anchor_idx = i;
        }
    }
    GGML_ASSERT(anchor_idx >= 0 && ggml_graph_node(graph.gf, n_nodes - 1) == packed);
    if (block_size == 1) {
        GGML_ASSERT(candidates_idx == -1 && unary_rows_idx == -1 && gate_idx == -1);
    } else {
        GGML_ASSERT(0 <= logits_idx && logits_idx < candidates_idx && candidates_idx < unary_rows_idx);
        GGML_ASSERT(unary_rows_idx < unary_idx && unary_idx < gate_idx && gate_idx < anchor_idx);
    }
}

static void test_selector(ggml_backend_t cpu, int tokens_per_block, int trained_block_size, bool remapped, float softcap) {
    constexpr float logit_scale = 0.5f;
    constexpr float missing = -std::numeric_limits<float>::infinity();
    constexpr std::array<int64_t, 5> d2t = { 4, 1, 6, 0, 3 };
    constexpr float raw_scores[][5] = {
        { 0.0f,  2.0f, 1.0f,  2.0f, -1.0f },
        { 5.0f,  3.0f, 3.0f,  1.0f, -2.0f },
        { 1.0f, -2.0f, 6.0f,  2.0f,  3.0f },
        { 3.0f,  1.0f, 4.0f, -3.0f,  7.0f },
    };
    const int block_size = std::min(tokens_per_block, trained_block_size);
    const int n_tokens = tokens_per_block * n_blocks;
    const int head_rows = remapped ? int(d2t.size()) : n_vocab + 2;
    GGML_ASSERT(n_tokens <= n_embd);

    llama_model_dflash model(llama_model_default_params());
    model.hparams.n_embd = n_embd;
    model.hparams.n_layer_all = 1;
    model.hparams.dflash_selector_top_k = top_k;
    model.hparams.dflash_selector_rank = rank;
    model.hparams.dflash_block_size = trained_block_size;
    model.hparams.dflash_softcap_post = softcap > 0.0f;
    model.hparams.f_final_logit_softcapping = softcap;

    llm_graph_result result(256);
    llama_adapter_loras loras;
    llm_graph_params params = {};
    params.model = &model;
    params.res = &result;
    params.loras = &loras;
    params.cparams.act_type = GGML_TYPE_F32;
    params.ubatch.n_seqs_unq = n_blocks;
    params.ubatch.n_tokens = n_tokens;
    params.cb = [](const llama_ubatch &, ggml_tensor * node, const char * name, int) {
        ggml_set_name(node, name);
    };
    llm_graph_context graph(params);
    ggml_context * ctx = graph.ctx0;

    ggml_tensor * tokens = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_tokens);
    ggml_tensor * head = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, head_rows);
    model.dflash_selector_hidden = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, rank);
    model.dflash_selector_prev   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, rank, n_vocab);
    model.dflash_selector_next   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, rank, n_vocab);
    result.t_embd = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, n_tokens);

    // Supply the final logit view consumed by the selector for each head layout.
    ggml_tensor * raw = graph.build_lora_mm(head, result.t_embd);
    ggml_tensor * mapping = nullptr;
    if (remapped) {
        raw = ggml_scale(ctx, raw, logit_scale);
        mapping = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, head_rows);
        ggml_tensor * expanded = ggml_fill(ctx, ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, n_vocab, n_tokens), missing);
        ggml_tensor * scattered = ggml_set_rows(ctx, expanded, ggml_reshape_3d(ctx, raw, 1, head_rows, n_tokens), mapping);
        result.t_logits = ggml_reshape_2d(ctx, scattered, n_vocab, n_tokens);
    } else {
        ggml_tensor * trimmed = ggml_cont(ctx, ggml_view_2d(ctx, raw, n_vocab, n_tokens, raw->nb[1], 0));
        result.t_logits = ggml_scale(ctx, trimmed, logit_scale);
    }

    build_dflash2_selector(graph, model, nullptr);
    GGML_ASSERT(!result.t_h_nextn && ggml_graph_n_nodes(graph.gf) == 0);
    build_dflash2_selector(graph, model, tokens);
    check_graph(graph, block_size);
    graph.build_logits();

    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx, cpu));
    GGML_ASSERT(buffer);
    std::vector<int32_t> token_ids(n_tokens, 0);
    token_ids[0] = 1;
    token_ids[tokens_per_block] = 6;
    ggml_backend_tensor_set(tokens, token_ids.data(), 0, ggml_nbytes(tokens));
    if (mapping) {
        ggml_backend_tensor_set(mapping, d2t.data(), 0, ggml_nbytes(mapping));
    }

    std::vector<float> embeddings(n_embd * n_tokens, 0.0f);
    std::vector<float> head_weights(n_embd * head_rows, 0.0f);
    std::vector<std::array<float, n_vocab>> logits(n_tokens);
    for (int row = 0; row < n_tokens; ++row) {
        // One-hot embeddings make the head and gate results select one weight per row.
        embeddings[row * n_embd + row] = 1.0f;
        logits[row].fill(missing);
        const int pattern = (row + row / tokens_per_block) % 4;
        for (int id = 0; id < head_rows; ++id) {
            const float score = id < 5 ? raw_scores[pattern][id] : (id < n_vocab ? -4.0f : 20.0f + id);
            head_weights[id * n_embd + row] = score;
            if (remapped || id < n_vocab) {
                logits[row][remapped ? d2t[id] : id] = logit_scale * score;
            }
        }
    }
    std::array<float, rank * n_embd> gate_weights;
    for (int d = 0; d < rank; ++d) {
        for (int channel = 0; channel < n_embd; ++channel) {
            gate_weights[d * n_embd + channel] = (channel + 1 - 3 * d) * 0.125f;
        }
    }
    std::array<float, n_vocab * rank> prev_weights;
    std::array<float, n_vocab * rank> next_weights;
    for (int id = 0; id < n_vocab; ++id) {
        for (int d = 0; d < rank; ++d) {
            prev_weights[id * rank + d] = (2 + id - 3 * d) * 0.125f;
            next_weights[id * rank + d] = (3 + 2 * d - id) * 0.125f;
        }
    }
    ggml_backend_tensor_set(result.t_embd, embeddings.data(), 0, ggml_nbytes(result.t_embd));
    ggml_backend_tensor_set(head, head_weights.data(), 0, ggml_nbytes(head));
    ggml_backend_tensor_set(model.dflash_selector_hidden, gate_weights.data(), 0, ggml_nbytes(model.dflash_selector_hidden));
    ggml_backend_tensor_set(model.dflash_selector_prev, prev_weights.data(), 0, ggml_nbytes(model.dflash_selector_prev));
    ggml_backend_tensor_set(model.dflash_selector_next, next_weights.data(), 0, ggml_nbytes(model.dflash_selector_next));

    GGML_ASSERT(ggml_backend_graph_compute(cpu, graph.gf) == GGML_STATUS_SUCCESS);
    std::vector<float> lattice(n_embd * block_size * n_blocks);
    ggml_backend_tensor_get(result.t_h_nextn, lattice.data(), 0, ggml_nbytes(result.t_h_nextn));
    for (int block = 0; block < n_blocks; ++block) {
        const int input_start = block * tokens_per_block;
        const float * output = lattice.data() + block * block_size * n_embd;
        GGML_ASSERT(std::all_of(output, output + n_embd, [](float value) { return value == 0.0f; }));
        for (int pos = 1; pos < block_size; ++pos) {
            const int row = input_start + pos;
            output += n_embd;
            auto sorted = logits[row];
            std::sort(sorted.rbegin(), sorted.rend());
            std::array<float, top_k> selected;
            for (int candidate = 0; candidate < top_k; ++candidate) {
                GGML_ASSERT(output[candidate] >= 0.0f && output[candidate] < n_vocab);
                const int id = static_cast<int>(output[candidate]);
                GGML_ASSERT(output[candidate] == id);
                GGML_ASSERT(std::find(output, output + candidate, output[candidate]) == output + candidate);
                selected[candidate] = logits[row][id];

                for (int predecessor = 0; predecessor < top_k; ++predecessor) {
                    // The preceding lattice row has already had its candidate IDs checked.
                    const int prev = pos == 1 ? token_ids[input_start] : static_cast<int>(output[predecessor - n_embd]);
                    float expected = logits[row][id];
                    for (int d = 0; d < rank; ++d) {
                        expected += prev_weights[prev * rank + d] * gate_weights[d * n_embd + row] * next_weights[id * rank + d];
                    }
                    if (softcap > 0.0f) {
                        expected = softcap * std::tanh(expected / softcap);
                    }
                    GGML_ASSERT(std::fabs(output[top_k + predecessor * top_k + candidate] - expected) < 1e-5f);
                }
            }
            std::sort(selected.rbegin(), selected.rend());
            GGML_ASSERT(std::equal(selected.begin(), selected.end(), sorted.begin()));
            GGML_ASSERT(std::all_of(output + top_k * (top_k + 1), output + n_embd, [](float value) { return value == 0.0f; }));
        }
    }
}

int main() {
    ggml_backend_load_all();
    ggml_backend_ptr cpu(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr));
    GGML_ASSERT(cpu);
    test_selector(cpu.get(), 1, 4, false, 0.0f);
    test_selector(cpu.get(), 4, 1, true, 0.0f);
    test_selector(cpu.get(), 2, 4, false, 0.0f);
    test_selector(cpu.get(), 4, 3, true, 2.0f);
    test_selector(cpu.get(), 4, 4, false, 0.0f);
}
