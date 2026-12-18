#include "models.h"
#include "llama-kv-cache.h"
#include "llama-memory-recurrent.h"

void llama_model_qwen35::load_arch_hparams(llama_model_loader & ml) {
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS,       hparams.f_norm_rms_eps);
    ml.get_key_or_arr(LLM_KV_ROPE_DIMENSION_SECTIONS,    hparams.rope_sections, 4, true);

    // Load linear attention (gated delta net) parameters
    ml.get_key(LLM_KV_SSM_CONV_KERNEL,    hparams.ssm_d_conv);
    ml.get_key(LLM_KV_SSM_INNER_SIZE,     hparams.ssm_d_inner);
    ml.get_key(LLM_KV_SSM_STATE_SIZE,     hparams.ssm_d_state);
    ml.get_key(LLM_KV_SSM_TIME_STEP_RANK, hparams.ssm_dt_rank);
    ml.get_key(LLM_KV_SSM_GROUP_COUNT,    hparams.ssm_n_group);

    // Mark recurrent layers (linear attention layers). MTP layers are dense
    // attention-only and must be flagged non-recurrent.
    if (!ml.get_key_or_arr(LLM_KV_ATTENTION_RECURRENT_LAYERS, hparams.is_recr_impl, hparams.n_layer_all, false)) {
        uint32_t full_attn_interval = 4;
        ml.get_key(LLM_KV_FULL_ATTENTION_INTERVAL, full_attn_interval, false);
        for (uint32_t i = 0; i < hparams.n_layer_all; ++i) {
            hparams.is_recr_impl[i] = (i < hparams.n_layer()) && ((i + 1) % full_attn_interval != 0);
        }
    }

    switch (hparams.n_layer()) {
        case 24: type = hparams.n_embd == 1024 ? LLM_TYPE_0_8B : LLM_TYPE_2B; break;
        case 32: type = hparams.n_embd == 2560 ? LLM_TYPE_4B : LLM_TYPE_9B; break;
        case 64: type = LLM_TYPE_27B; break;
        default: type = LLM_TYPE_UNKNOWN;
    }
}

void llama_model_qwen35::load_arch_tensors(llama_model_loader & ml) {
    LLAMA_LOAD_LOCALS;

    const bool mtp_only = (hparams.n_layer_nextn > 0) && (ml.get_weight("blk.0.attn_norm.weight") == nullptr);
    const int trunk_flags = mtp_only ? TENSOR_NOT_REQUIRED : 0;
    int mtp_flags = !ml.load_mtp ? TENSOR_SKIP : 0;

    // q/k/v of an attention layer and gate/up of a dense FFN can be row ranges of one parent each (no bytes of their own),
    // so decode and verify widths run one matmul per group. Only on a GPU layer with no row or tensor split, and only for
    // plain weights (no biases or scales). The parent takes the parts' Hadamard transform (llama_model_base::load_tensors).
    const auto views_on_gpu = [&](int il) {
        return dev_layer(il) != nullptr && ggml_backend_dev_type(dev_layer(il)) != GGML_BACKEND_DEVICE_TYPE_CPU &&
               split_mode() != LLAMA_SPLIT_MODE_ROW && split_mode() != LLAMA_SPLIT_MODE_TENSOR;
    };
    const auto meta = [&](llm_tensor t, const char * suffix, int il) {
        return ml.get_tensor_meta(tn(t, suffix, il).str().c_str());
    };
    tok_embd = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), { n_embd, n_vocab }, 0);

    // output
    output_norm = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM, "weight"), { n_embd }, 0);
    output = create_tensor(tn(LLM_TENSOR_OUTPUT, "weight"), { n_embd, n_vocab }, TENSOR_NOT_REQUIRED);

    // if output is NULL, init from the input tok embed
    if (output == NULL) {
        output = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), { n_embd, n_vocab }, TENSOR_DUPLICATED);
    }

    auto load_block_trunk = [&](int il, int flags) {
        auto & layer = layers[il];

        // Calculate dimensions from hyperparameters
        const int64_t head_k_dim = hparams.ssm_d_state;
        const int64_t head_v_dim = hparams.ssm_d_state;
        const int64_t n_k_heads  = hparams.ssm_n_group;
        const int64_t n_v_heads  = hparams.ssm_dt_rank;
        const int64_t key_dim    = head_k_dim * n_k_heads;
        const int64_t value_dim  = head_v_dim * n_v_heads;
        const int64_t conv_dim   = key_dim * 2 + value_dim;

        layer.attn_norm      = create_tensor(tn(LLM_TENSOR_ATTN_NORM,      "weight", il), { n_embd }, flags);
        layer.attn_post_norm = create_tensor(tn(LLM_TENSOR_ATTN_POST_NORM, "weight", il), { n_embd }, flags);

        if (!hparams.is_recr(il)) {
            // Attention layers: wq (with gate), wk, wv as row ranges of one wqkv parent when they are plain weights of one type
            const bool qkv_views = flags == 0 && views_on_gpu(il) &&
                    meta(LLM_TENSOR_ATTN_Q, "weight", il) != nullptr &&
                    meta(LLM_TENSOR_ATTN_K, "weight", il) != nullptr && meta(LLM_TENSOR_ATTN_V, "weight", il) != nullptr &&
                    meta(LLM_TENSOR_ATTN_Q, "weight", il)->type == meta(LLM_TENSOR_ATTN_K, "weight", il)->type &&
                    meta(LLM_TENSOR_ATTN_Q, "weight", il)->type == meta(LLM_TENSOR_ATTN_V, "weight", il)->type &&
                    meta(LLM_TENSOR_ATTN_QKV, "weight", il) == nullptr &&
                    meta(LLM_TENSOR_ATTN_Q, "bias", il) == nullptr && meta(LLM_TENSOR_ATTN_K, "bias", il) == nullptr &&
                    meta(LLM_TENSOR_ATTN_V, "bias", il) == nullptr &&
                    meta(LLM_TENSOR_ATTN_Q, "scale", il) == nullptr && meta(LLM_TENSOR_ATTN_K, "scale", il) == nullptr &&
                    meta(LLM_TENSOR_ATTN_V, "scale", il) == nullptr;
            if (qkv_views) {
                const int qkv_flags = flags | llama_model_loader::TENSOR_QKV_VIEW;
                layer.wq = create_tensor(tn(LLM_TENSOR_ATTN_Q, "weight", il), { n_embd, n_embd_head_k * n_head * 2 }, qkv_flags);
                layer.wk = create_tensor(tn(LLM_TENSOR_ATTN_K, "weight", il), { n_embd, n_embd_k_gqa },              qkv_flags);
                layer.wv = create_tensor(tn(LLM_TENSOR_ATTN_V, "weight", il), { n_embd, n_embd_v_gqa },              qkv_flags);
                layer.wqkv = layer.wq->view_src;
            } else {
                create_tensor_qkv(layer, il, n_embd, n_embd_head_k * n_head * 2, n_embd_k_gqa, n_embd_v_gqa, flags);
            }
            layer.wo = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "weight", il), { n_embd_head_k * n_head, n_embd }, flags);

            // Q/K normalization for attention layers
            layer.attn_q_norm = create_tensor(tn(LLM_TENSOR_ATTN_Q_NORM, "weight", il), { n_embd_head_k }, flags);
            layer.attn_k_norm = create_tensor(tn(LLM_TENSOR_ATTN_K_NORM, "weight", il), { n_embd_head_k }, flags);
        } else {
            // Linear attention (gated delta net) specific tensors
            // Create tensors with calculated dimensions
            // EXL3 fused layout: attn_qkv = [in_proj_qkv | in_proj_z] (ne1 = conv_dim + value_dim) and attn_gate absent;
            // the graph splits the fused output with views (build_qkvz).
            const ggml_tensor * qkv_meta = ml.get_tensor_meta(tn(LLM_TENSOR_ATTN_QKV, "weight", il).str().c_str());
            const bool fused_qkvz = qkv_meta != nullptr && qkv_meta->ne[1] == conv_dim + value_dim;
            layer.wqkv           = create_tensor(tn(LLM_TENSOR_ATTN_QKV,       "weight", il), { n_embd, fused_qkvz ? conv_dim + value_dim : conv_dim }, TENSOR_NOT_REQUIRED);
            layer.wqkv_gate      = create_tensor(tn(LLM_TENSOR_ATTN_GATE,      "weight", il), { n_embd, value_dim }, TENSOR_NOT_REQUIRED);
            GGML_ASSERT(!fused_qkvz || layer.wqkv_gate == nullptr);
            layer.ssm_conv1d     = create_tensor(tn(LLM_TENSOR_SSM_CONV1D,     "weight", il), { hparams.ssm_d_conv, conv_dim }, flags);
            layer.ssm_dt         = create_tensor(tn(LLM_TENSOR_SSM_DT,         "bias",   il), { hparams.ssm_dt_rank }, flags);
            layer.ssm_a          = create_tensor(tn(LLM_TENSOR_SSM_A_NOSCAN,             il), { hparams.ssm_dt_rank }, flags);
            // ssm_beta and ssm_alpha are views of one [n_embd, 2*n_v_heads] tensor, so T=1 decode runs them as one GEMV
            // (a GPU layer with no row or tensor split: a split buffer type would split the views' rows; the default
            // layer split keeps each layer's buffer whole)
            const ggml_tensor * beta_meta  = ml.get_tensor_meta(tn(LLM_TENSOR_SSM_BETA,  "weight", il).str().c_str());
            const ggml_tensor * alpha_meta = ml.get_tensor_meta(tn(LLM_TENSOR_SSM_ALPHA, "weight", il).str().c_str());
            const bool fused_ba = beta_meta != nullptr && alpha_meta != nullptr && beta_meta->type == alpha_meta->type &&
                    views_on_gpu(il);
            const int  ba_flags = fused_ba ? flags | llama_model_loader::TENSOR_SSM_BETA_ALPHA_VIEW : flags;
            layer.ssm_beta       = create_tensor(tn(LLM_TENSOR_SSM_BETA,       "weight", il), { n_embd, n_v_heads }, ba_flags);
            layer.ssm_alpha      = create_tensor(tn(LLM_TENSOR_SSM_ALPHA,      "weight", il), { n_embd, n_v_heads }, ba_flags);
            layer.ssm_beta_alpha_fused = fused_ba && layer.ssm_beta && layer.ssm_alpha ? layer.ssm_beta->view_src : nullptr;
            layer.ssm_norm       = create_tensor(tn(LLM_TENSOR_SSM_NORM,       "weight", il), { head_v_dim }, flags);
            layer.ssm_out        = create_tensor(tn(LLM_TENSOR_SSM_OUT,        "weight", il), { value_dim, n_embd }, flags);
        }

        // EXL3 fused layout: ffn_up = [ffn_gate | ffn_up] (ne1 = 2*n_ff) and ffn_gate absent (the FFN uses swiglu).
        const ggml_tensor * up_meta = ml.get_tensor_meta(tn(LLM_TENSOR_FFN_UP, "weight", il).str().c_str());
        const bool fused_gate_up = up_meta != nullptr && up_meta->ne[1] == 2 * n_ff;
        // plain gate and up of one type, on a GPU layer: ffn_gate / ffn_up are row ranges of one parent (see the graph)
        const bool gate_up_views = !fused_gate_up && flags == 0 && views_on_gpu(il) &&
                meta(LLM_TENSOR_FFN_GATE, "weight", il) != nullptr && up_meta != nullptr &&
                meta(LLM_TENSOR_FFN_GATE, "weight", il)->type == up_meta->type &&
                meta(LLM_TENSOR_FFN_GATE, "scale", il) == nullptr && meta(LLM_TENSOR_FFN_UP, "scale", il) == nullptr;
        const int gate_up_flags = gate_up_views ? flags | llama_model_loader::TENSOR_GATE_UP_VIEW : flags;
        layer.ffn_gate = create_tensor(tn(LLM_TENSOR_FFN_GATE, "weight", il), {n_embd,   n_ff}, fused_gate_up ? (flags | TENSOR_NOT_REQUIRED) : gate_up_flags);
        layer.ffn_down = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", il), {  n_ff, n_embd}, flags);
        layer.ffn_up   = create_tensor(tn(LLM_TENSOR_FFN_UP,   "weight", il), {n_embd, fused_gate_up ? 2 * n_ff : n_ff}, gate_up_flags);
        GGML_ASSERT(!fused_gate_up || layer.ffn_gate == nullptr);

        // Require every tensor when the parallel branch is enabled.
        if (hparams.n_ff_par > 0) {
            const int64_t n_ff_par = hparams.n_ff_par;
            layer.ffn_gate_par = create_tensor(tn(LLM_TENSOR_FFN_GATE_PAR, "weight", il), {n_embd,   n_ff_par}, flags);
            layer.ffn_down_par = create_tensor(tn(LLM_TENSOR_FFN_DOWN_PAR, "weight", il), {n_ff_par, n_embd}, flags);
            layer.ffn_up_par   = create_tensor(tn(LLM_TENSOR_FFN_UP_PAR,   "weight", il), {n_embd,   n_ff_par}, flags);
        }
    };

    auto load_block_mtp = [&](int il) {
        auto & layer = layers[il];

        // MTP block looks like a full-attention Qwen3.5 decoder block.
        layer.attn_norm      = create_tensor(tn(LLM_TENSOR_ATTN_NORM,      "weight", il), { n_embd }, mtp_flags);
        layer.attn_post_norm = create_tensor(tn(LLM_TENSOR_ATTN_POST_NORM, "weight", il), { n_embd }, mtp_flags);

        create_tensor_qkv(layer, il, n_embd, n_embd_head_k * n_head * 2, n_embd_k_gqa, n_embd_v_gqa, mtp_flags);
        layer.wo          = create_tensor(tn(LLM_TENSOR_ATTN_OUT,    "weight", il), { n_embd_head_k * n_head, n_embd }, mtp_flags);
        layer.attn_q_norm = create_tensor(tn(LLM_TENSOR_ATTN_Q_NORM, "weight", il), { n_embd_head_k }, mtp_flags);
        layer.attn_k_norm = create_tensor(tn(LLM_TENSOR_ATTN_K_NORM, "weight", il), { n_embd_head_k }, mtp_flags);

        // EXL3 fused layout: ffn_up = [ffn_gate | ffn_up] (ne1 = 2*n_ff) and ffn_gate absent (the FFN uses swiglu).
        const ggml_tensor * up_meta = ml.get_tensor_meta(tn(LLM_TENSOR_FFN_UP, "weight", il).str().c_str());
        const bool fused_gate_up = up_meta != nullptr && up_meta->ne[1] == 2 * n_ff;
        layer.ffn_gate = create_tensor(tn(LLM_TENSOR_FFN_GATE, "weight", il), {n_embd,   n_ff}, fused_gate_up ? (mtp_flags | TENSOR_NOT_REQUIRED) : mtp_flags);
        layer.ffn_down = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", il), {  n_ff, n_embd}, mtp_flags);
        layer.ffn_up   = create_tensor(tn(LLM_TENSOR_FFN_UP,   "weight", il), {n_embd, fused_gate_up ? 2 * n_ff : n_ff}, mtp_flags);
        GGML_ASSERT(!fused_gate_up || layer.ffn_gate == nullptr);

        // NextN-specific tensors that define the MTP block.
        layer.nextn.eh_proj          = create_tensor(tn(LLM_TENSOR_NEXTN_EH_PROJ,          "weight", il), { 2 * n_embd, n_embd }, mtp_flags);
        layer.nextn.enorm            = create_tensor(tn(LLM_TENSOR_NEXTN_ENORM,            "weight", il), { n_embd },              mtp_flags);
        layer.nextn.hnorm            = create_tensor(tn(LLM_TENSOR_NEXTN_HNORM,            "weight", il), { n_embd },              mtp_flags);
        layer.nextn.embed_tokens     = create_tensor(tn(LLM_TENSOR_NEXTN_EMBED_TOKENS,     "weight", il), { n_embd, n_vocab },     mtp_flags|TENSOR_NOT_REQUIRED);
        layer.nextn.shared_head_head = create_tensor(tn(LLM_TENSOR_NEXTN_SHARED_HEAD_HEAD, "weight", il), { n_embd, n_vocab },     mtp_flags|TENSOR_NOT_REQUIRED);
        layer.nextn.shared_head_norm = create_tensor(tn(LLM_TENSOR_NEXTN_SHARED_HEAD_NORM, "weight", il), { n_embd },              mtp_flags|TENSOR_NOT_REQUIRED);
    };

    for (int i = 0; i < n_layer; ++i) {
        load_block_trunk(i, trunk_flags);
    }
    for (int i = n_layer; i < n_layer_all; ++i) {
        load_block_mtp(i);
    }
}

std::unique_ptr<llm_graph_context> llama_model_qwen35::build_arch_graph(const llm_graph_params & params) const {
    if (params.gtype == LLM_GRAPH_TYPE_DECODER_MTP) {
        return std::make_unique<graph_mtp>(*this, params);
    }
    return std::make_unique<graph>(*this, params);
}

llama_model_qwen35::graph::graph(const llama_model & model, const llm_graph_params & params) :
    llm_build_delta_net_base(params), model(model) {
    const int64_t n_embd_head = hparams.n_embd_head_v();

    GGML_ASSERT(n_embd_head == hparams.n_embd_head_k());

    int sections[4];
    std::copy(std::begin(hparams.rope_sections), std::begin(hparams.rope_sections) + 4, sections);

    ggml_tensor * cur;
    ggml_tensor * inpL;

    inpL = build_inp_embd(model.tok_embd);

    cb(inpL, "model.input_embed", -1);

    auto * inp = build_inp_mem_hybrid();

    ggml_tensor * inp_pos     = build_inp_pos();
    ggml_tensor * inp_out_ids = build_inp_out_ids();

    // set when the last layer's rows were already selected (never select twice)
    bool last_rows_selected = false;

    // V3-18: plain-lane zero-output ubatches discard every row of the last layer at the
    // result get_rows, so the last layer needs no FFN and (stage 2) no attention output.
    const bool plain_last_zero_out = !cparams.embeddings_nextn && inp_out_ids && inp_out_ids->ne[0] == 0;

    // MTP/NextN layers are loaded as extra decoder blocks but not executed in the main pass.
    for (int il = 0; il < n_layer; ++il) {
        res->t_layer_inp[il] = inpL;

        ggml_tensor * inpSA = inpL;

        cur = build_norm(inpL, model.layers[il].attn_norm, nullptr, LLM_NORM_RMS, il);
        cb(cur, "attn_norm", il);

        ggml_build_forward_expand(gf, cur);

        // Determine layer type and build appropriate attention mechanism
        if (hparams.is_recr(il)) {
            // Linear attention layer (gated delta net)
            cur = build_layer_attn_linear(inp->get_recr(), cur, il);
        } else if (il == n_layer - 1 && plain_last_zero_out) {
            // V3-18 stage 2: no output row can observe the attention output, so build the
            // K/V store only; the residual passthrough feeds the (empty) selection below.
            cur = build_layer_attn_kv_only(inp->get_attn(), cur, inp_pos, sections, il);
        } else {
            // Full attention layer
            cur = build_layer_attn(inp->get_attn(), cur, inp_pos, sections, il);
        }

        // V3-18: on the plain lane a zero-output ubatch discards every row of the last
        // layer at the result get_rows, so select (empty) here and skip that get_rows.
        bool select_last_rows = il == n_layer - 1 && inp_out_ids &&
            (cparams.embeddings_nextn_masked || plain_last_zero_out);
        if (select_last_rows) {
            last_rows_selected = true;
            cur   = ggml_get_rows(ctx0, cur,   inp_out_ids);
            inpSA = ggml_get_rows(ctx0, inpSA, inp_out_ids);
        }

        // Residual connection
        cur = ggml_add(ctx0, cur, inpSA);
        cb(cur, "attn_residual", il);

        // Save the tensor before post-attention norm for residual connection
        ggml_tensor * ffn_residual = cur;

        // Post-attention norm
        ggml_tensor * attn_post_norm = build_norm(cur, model.layers[il].attn_post_norm, nullptr, LLM_NORM_RMS, il);
        cb(attn_post_norm, "attn_post_norm", il);

        // Dense FFN layer - without residual connection
        cur = build_layer_ffn(attn_post_norm, il);
        cb(cur, "ffn_out", il);

        // Residual connection for FFN - add to the tensor from before post_attention_layernorm
        cur = ggml_add(ctx0, cur, ffn_residual);
        cb(cur, "post_ffn", il);

        cur = build_cvec(cur, il);
        cb(cur, "l_out", il);

        // Input for next layer
        inpL = cur;
    }
    cur = inpL;

    cur = build_norm(cur, model.output_norm, nullptr, LLM_NORM_RMS, -1);

    cb(cur, "h_nextn", -1);
    res->t_h_nextn = cur;

    if (!cparams.embeddings_nextn_masked && inp_out_ids && !last_rows_selected) {
        cur = ggml_get_rows(ctx0, cur, inp_out_ids);
    }

    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    // LM head
    cur = build_lora_mm(model.output, cur, model.output_s);

    cb(cur, "result_output", -1);
    res->t_logits = cur;

    ggml_build_forward_expand(gf, cur);
}

std::pair<ggml_tensor *, ggml_tensor *> llama_model_qwen35::graph::build_qkvz(
                ggml_tensor * input,
                        int   il) {
    const int64_t n_seqs       = ubatch.n_seqs;
    const int64_t n_seq_tokens = ubatch.n_seq_tokens;

    if (model.layers[il].wqkv_gate == nullptr) {
        // EXL3 fused [in_proj_qkv | in_proj_z]: one matmul, split by views
        const int64_t n_tok     = n_seq_tokens * n_seqs;
        const int64_t value_dim = hparams.ssm_d_state * hparams.ssm_dt_rank;
        const int64_t conv_dim  = model.layers[il].wqkv->ne[1] - value_dim;
        GGML_ASSERT(model.layers[il].wqkv_s == nullptr && model.layers[il].wqkv_gate_s == nullptr);

        ggml_tensor * qkvz = build_lora_mm(model.layers[il].wqkv, input, nullptr);
        cb(qkvz, "linear_attn_qkvz", il);
        const size_t es = ggml_element_size(qkvz);

        ggml_tensor * qkv_mixed = ggml_view_2d(ctx0, qkvz, conv_dim, n_tok, qkvz->nb[1], 0);
        qkv_mixed = ggml_cont_3d(ctx0, qkv_mixed, conv_dim, n_seq_tokens, n_seqs);
        cb(qkv_mixed, "linear_attn_qkv_mixed", il);

        ggml_tensor * z = ggml_view_2d(ctx0, qkvz, value_dim, n_tok, qkvz->nb[1], conv_dim * es);
        z = ggml_cont(ctx0, z);
        cb(z, "z", il);

        return { qkv_mixed, z };
    }

    ggml_tensor * qkv_mixed = build_lora_mm(model.layers[il].wqkv, input, model.layers[il].wqkv_s);
    qkv_mixed = ggml_reshape_3d(ctx0, qkv_mixed, qkv_mixed->ne[0], n_seq_tokens, n_seqs);
    cb(qkv_mixed, "linear_attn_qkv_mixed", il);

    ggml_tensor * z = build_lora_mm(model.layers[il].wqkv_gate, input, model.layers[il].wqkv_gate_s);
    cb(z, "z", il);

    return { qkv_mixed, z };
}

ggml_tensor * llama_model_qwen35::graph::build_norm_gated(
        ggml_tensor * input,
        ggml_tensor * weights,
        ggml_tensor * gate,
        int           layer) {
    ggml_tensor * normalized = build_norm(input, weights, nullptr, LLM_NORM_RMS, layer);
    ggml_tensor * gated_silu = ggml_silu(ctx0, gate);

    return ggml_mul(ctx0, normalized, gated_silu);
}

// Dense SwiGLU FFN of a layer: separate gate/up (silu(gate)*up), or (EXL3 fused layout) one ffn_up = [gate | up]
// matmul followed by ggml_swiglu (silu of the first half times the second half).
static ggml_tensor * qwen35_build_dense_ffn(llm_graph_context & g, const llama_layer & layer, ggml_tensor * cur, int il) {
    if (layer.ffn_gate == nullptr) {
        GGML_ASSERT(layer.ffn_up_s == nullptr && layer.ffn_gate_s == nullptr);
        return g.build_ffn(cur,
            layer.ffn_up,   nullptr, nullptr,
            nullptr,        nullptr, nullptr,
            layer.ffn_down, nullptr, layer.ffn_down_s,
            nullptr,
            LLM_FFN_SWIGLU, LLM_FFN_SEQ, il);
    }
    // gate and up are row ranges of one parent (loader): a decode or draft-verify batch runs one matmul over [gate | up]
    // and swiglu; LoRA adapters are looked up per weight, so with any loaded they keep the separate matmuls
    if (layer.ffn_gate->view_src != nullptr && layer.ffn_gate->view_src == layer.ffn_up->view_src &&
            layer.ffn_up_s == nullptr && layer.ffn_gate_s == nullptr && g.n_tokens <= 8 && (!g.loras || g.loras->empty())) {
        return g.build_ffn(cur,
            layer.ffn_up->view_src, nullptr, nullptr,
            nullptr,                nullptr, nullptr,
            layer.ffn_down,         nullptr, layer.ffn_down_s,
            nullptr,
            LLM_FFN_SWIGLU, LLM_FFN_SEQ, il);
    }
    return g.build_ffn(cur,
        layer.ffn_up,   nullptr, layer.ffn_up_s,
        layer.ffn_gate, nullptr, layer.ffn_gate_s,
        layer.ffn_down, nullptr, layer.ffn_down_s,
        nullptr,
        LLM_FFN_SILU, LLM_FFN_PAR, il);
}

// Q(+gate)/K/V projections for a row range that is not the whole ubatch (the batched MTP draft block), where
// llm_graph_context::build_qkv cannot be used because it views n_tokens rows. Separate wq/wk/wv, or (EXL3 fused
// layout) one wqkv matmul [attn_q(with gate) | attn_k | attn_v] split by views. Qfull is [(n_embd_head*2)*n_head, n_tok]
// (row stride in nb[1]), K/V are [n_embd_head, n_head_kv, n_tok] views.
static void qwen35_build_qkv_rows(
        llm_graph_context & g,
        const llama_layer & layer,
        ggml_tensor *       cur,
        int64_t             n_tok,
        ggml_tensor *&      Qfull,
        ggml_tensor *&      K,
        ggml_tensor *&      V,
        int                 il) {
    ggml_context * ctx0 = g.ctx0;
    const int64_t n_head      = g.n_head;
    const int64_t n_head_kv   = g.n_head_kv;
    const int64_t n_embd_head = g.hparams.n_embd_head_v();

    if (layer.wqkv != nullptr) {
        GGML_ASSERT(layer.wqkv_s == nullptr && layer.wqkv_b == nullptr);
        const int64_t n_q = n_embd_head * 2 * n_head;
        const int64_t n_k = n_embd_head * n_head_kv;
        const int64_t n_v = n_embd_head * n_head_kv;
        GGML_ASSERT(layer.wqkv->ne[1] == n_q + n_k + n_v);

        ggml_tensor * qkv = g.build_lora_mm(layer.wqkv, cur, nullptr);
        g.cb(qkv, "qkv_fused", il);
        const size_t es = ggml_element_size(qkv);

        Qfull = ggml_view_2d(ctx0, qkv, n_q, n_tok, qkv->nb[1], 0);
        K     = ggml_view_3d(ctx0, qkv, n_embd_head, n_head_kv, n_tok, es * n_embd_head, qkv->nb[1], es * n_q);
        V     = ggml_view_3d(ctx0, qkv, n_embd_head, n_head_kv, n_tok, es * n_embd_head, qkv->nb[1], es * (n_q + n_k));
        return;
    }

    Qfull = g.build_lora_mm(layer.wq, cur, layer.wq_s);
    K = g.build_lora_mm(layer.wk, cur, layer.wk_s);
    K = ggml_reshape_3d(ctx0, K, n_embd_head, n_head_kv, n_tok);
    V = g.build_lora_mm(layer.wv, cur, layer.wv_s);
    V = ggml_reshape_3d(ctx0, V, n_embd_head, n_head_kv, n_tok);
}

ggml_tensor * llama_model_qwen35::graph::build_layer_attn(
        llm_graph_input_attn_kv * inp,
        ggml_tensor *             cur,
        ggml_tensor *             inp_pos,
        int *                     sections,
        int                       il) {
    const int64_t n_embd_head = hparams.n_embd_head_v();
    GGML_ASSERT(n_embd_head == hparams.n_embd_head_k());

    // Order: joint QG projection, QG split, Q norm, KV projection, K norm, RoPE, attention

    // Qwen3Next uses a single Q projection that outputs query + gate
    auto [Qcur_full, Kcur, Vcur] = build_qkv(model.layers[il], cur,
            n_embd_head * 2, n_head,
            n_embd_head,     n_head_kv,
            n_embd_head,     n_head_kv,
            il, false);
    cb(Qcur_full, "Qcur_full", il);
    cb(Kcur, "Kcur", il);
    cb(Vcur, "Vcur", il);

    ggml_tensor * Qcur = ggml_view_3d(ctx0, Qcur_full, n_embd_head, n_head, n_tokens,
        ggml_element_size(Qcur_full) * n_embd_head * 2,
        ggml_element_size(Qcur_full) * n_embd_head * 2 * n_head, 0);
    cb(Qcur, "Qcur_reshaped", il);

    // Apply Q normalization
    Qcur = build_norm(Qcur, model.layers[il].attn_q_norm, nullptr, LLM_NORM_RMS, il);
    cb(Qcur, "Qcur_normed", il);

    // Apply K normalization
    Kcur = ggml_reshape_3d(ctx0, Kcur, n_embd_head, n_head_kv, n_tokens);
    Kcur = build_norm(Kcur, model.layers[il].attn_k_norm, nullptr, LLM_NORM_RMS, il);
    cb(Kcur, "Kcur_normed", il);

    ggml_tensor * gate = ggml_view_3d(ctx0, Qcur_full, n_embd_head, n_head, n_tokens,
        ggml_element_size(Qcur_full) * n_embd_head * 2,
        ggml_element_size(Qcur_full) * n_embd_head * 2 * n_head,
        ggml_element_size(Qcur_full) * n_embd_head);
    gate = ggml_cont_2d(ctx0, gate, n_embd_head * n_head, n_tokens);
    cb(gate, "gate_reshaped", il);

    Vcur = ggml_reshape_3d(ctx0, Vcur, n_embd_head, n_head_kv, n_tokens);

    // Apply MRoPE
    Qcur = ggml_rope_multi(
            ctx0, Qcur, inp_pos, nullptr,
            n_rot, sections, rope_type, n_ctx_orig, freq_base, freq_scale,
            ext_factor, attn_factor, beta_fast, beta_slow
            );

    Kcur = ggml_rope_multi(
            ctx0, Kcur, inp_pos, nullptr,
            n_rot, sections, rope_type, n_ctx_orig, freq_base, freq_scale,
            ext_factor, attn_factor, beta_fast, beta_slow
            );

    cb(Qcur, "Qcur", il);
    cb(Kcur, "Kcur", il);
    cb(Vcur, "Vcur", il);

    // Attention computation
    const float kq_scale = hparams.f_attention_scale == 0.0f ? 1.0f / sqrtf(float(n_embd_head)) : hparams.f_attention_scale;

    cur = build_attn(inp,
                nullptr, nullptr, nullptr,
                Qcur, Kcur, Vcur, nullptr, nullptr, nullptr, kq_scale, il);
    cb(cur, "attn_pregate", il);

    ggml_tensor * gate_sigmoid = ggml_sigmoid(ctx0, gate);
    cb(gate_sigmoid, "gate_sigmoid", il);

    cur = ggml_mul(ctx0, cur, gate_sigmoid);
    cb(cur, "attn_gated", il);

    cur = build_lora_mm(model.layers[il].wo, cur, model.layers[il].wo_s);
    cb(cur, "attn_output", il);

    return cur;
}

// V3-18 stage 2: KV-only last layer for plain zero-output ubatches (the QWEN35_MTP_KV_ONLY
// pattern): build the K/V rot + store chain only and return the residual passthrough as the
// dead attention output; cache bytes are identical to the full path.
ggml_tensor * llama_model_qwen35::graph::build_layer_attn_kv_only(
        llm_graph_input_attn_kv * inp,
        ggml_tensor *             cur,
        ggml_tensor *             inp_pos,
        int *                     sections,
        int                       il) {
    const int64_t n_embd_head = hparams.n_embd_head_v();
    GGML_ASSERT(n_embd_head == hparams.n_embd_head_k());

    ggml_tensor * Kcur = build_lora_mm(model.layers[il].wk, cur, model.layers[il].wk_s);
    ggml_tensor * Vcur = build_lora_mm(model.layers[il].wv, cur, model.layers[il].wv_s);
    if (model.layers[il].wk_b) {
        Kcur = ggml_add(ctx0, Kcur, model.layers[il].wk_b);
    }
    if (model.layers[il].wv_b) {
        Vcur = ggml_add(ctx0, Vcur, model.layers[il].wv_b);
    }
    Kcur = ggml_reshape_3d(ctx0, Kcur, n_embd_head, n_head_kv, n_tokens);
    Vcur = ggml_reshape_3d(ctx0, Vcur, n_embd_head, n_head_kv, n_tokens);
    Kcur = build_norm(Kcur, model.layers[il].attn_k_norm, nullptr, LLM_NORM_RMS, il);
    Kcur = ggml_rope_multi(ctx0, Kcur, inp_pos, nullptr,
            n_rot, sections, rope_type, n_ctx_orig, freq_base, freq_scale,
            ext_factor, attn_factor, beta_fast, beta_slow);

    if (inp->self_k_rot) {
        Kcur = llama_mul_mat_hadamard(ctx0, Kcur, inp->self_k_rot);
    }
    if (inp->self_v_rot) {
        Vcur = llama_mul_mat_hadamard(ctx0, Vcur, inp->self_v_rot);
    }
    // k expanded after v, as in build_attn, to keep the rope-into-cache fusion
    ggml_build_forward_expand(gf, Vcur);
    ggml_build_forward_expand(gf, Kcur);
    ggml_build_forward_expand(gf, inp->mctx->cpy_k(ctx0, Kcur, inp->get_k_idxs(), il));
    ggml_build_forward_expand(gf, inp->mctx->cpy_v(ctx0, Vcur, inp->get_v_idxs(), il));
    ggml_build_forward_expand(gf, ggml_view_1d(ctx0, inp->get_kq_mask(), inp->get_kq_mask()->ne[0], 0));

    return cur;
}

ggml_tensor * llama_model_qwen35::graph::build_layer_attn_linear(
        llm_graph_input_rs * inp,
        ggml_tensor *        cur,
        int                  il) {
    const auto * mctx_cur = inp->mctx;

    const int64_t d_inner      = hparams.ssm_d_inner;
    const int64_t n_seqs       = ubatch.n_seqs;
    const int64_t head_k_dim   = hparams.ssm_d_state;
    const int64_t num_k_heads  = hparams.ssm_n_group;
    const int64_t num_v_heads  = hparams.ssm_dt_rank;
    const int64_t head_v_dim   = d_inner / num_v_heads;
    const int64_t n_seq_tokens = ubatch.n_seq_tokens;

    GGML_ASSERT(n_seqs != 0);
    GGML_ASSERT(ubatch.equal_seqs());
    GGML_ASSERT(ubatch.n_tokens == n_seq_tokens * n_seqs);

    // Input projections
    auto qkvz = build_qkvz(cur, il);
    ggml_tensor * qkv_mixed = qkvz.first;
    ggml_tensor * z         = qkvz.second;

    // T=1: one GEMV over the fused [ssm_beta; ssm_alpha] rows; beta and alpha are contiguous views of its output.
    // build_lora_mm finds the LoRA adapters and the EXL3 side of a weight by that weight's tensor, so the fused parent
    // would silently lose them (and the scale tensor is applied per weight): fuse only when neither weight has any
    // of them, else keep the two separate build_lora_mm calls below. The Hadamard rotation is not checked here: the
    // parent takes the parts' transform at load (llama_model_base::load_tensors), which requires both parts to match.
    const auto & ba_layer = model.layers[il];
    const auto has_side_input = [&](ggml_tensor * w) {
        for (const auto & lora : *loras) {
            if (lora.first->get_weight(w) != nullptr) {
                return true;
            }
        }
        return model_ref != nullptr && model_ref->exl3_side_of(w) != nullptr;
    };
    const bool fused_ba = ba_layer.ssm_beta_alpha_fused != nullptr && n_seq_tokens*n_seqs == 1 &&
            ba_layer.ssm_beta_s == nullptr && ba_layer.ssm_alpha_s == nullptr &&
            !has_side_input(ba_layer.ssm_beta) && !has_side_input(ba_layer.ssm_alpha);
    ggml_tensor * ba    = fused_ba ? build_lora_mm(ba_layer.ssm_beta_alpha_fused, cur) : nullptr;

    ggml_tensor * beta = fused_ba ? ggml_view_2d(ctx0, ba, num_v_heads, 1, num_v_heads*sizeof(float), 0)
        : build_lora_mm(model.layers[il].ssm_beta, cur, model.layers[il].ssm_beta_s);
    beta = ggml_reshape_4d(ctx0, beta, 1, num_v_heads, n_seq_tokens, n_seqs);
    cb(beta, "beta", il);

    beta = ggml_sigmoid(ctx0, beta);
    cb(beta, "beta_sigmoid", il);

    ggml_tensor * alpha = fused_ba ? ggml_view_2d(ctx0, ba, num_v_heads, 1, num_v_heads*sizeof(float), num_v_heads*sizeof(float))
        : build_lora_mm(model.layers[il].ssm_alpha, cur, model.layers[il].ssm_alpha_s);
    alpha = ggml_reshape_3d(ctx0, alpha, num_v_heads, n_seq_tokens, n_seqs);
    cb(alpha, "alpha", il);

    ggml_tensor * alpha_biased   = ggml_add(ctx0, alpha, model.layers[il].ssm_dt);
    ggml_tensor * alpha_softplus = ggml_softplus(ctx0, alpha_biased);
    cb(alpha_softplus, "a_softplus", il);

    ggml_tensor * gate = ggml_mul(ctx0, alpha_softplus, model.layers[il].ssm_a);  // -A_log.exp() * softplus
    cb(gate, "gate", il);

    gate = ggml_reshape_4d(ctx0, gate, 1, num_v_heads, n_seq_tokens, n_seqs);

    ggml_tensor * conv_states_all = mctx_cur->get_r_l(il);
    ggml_tensor * ssm_states_all  = mctx_cur->get_s_l(il);

    ggml_tensor * conv_kernel      = model.layers[il].ssm_conv1d;
    const int64_t conv_kernel_size = conv_kernel->ne[0];
    const int64_t conv_channels    = d_inner + 2 * hparams.ssm_n_group * hparams.ssm_d_state;

    ggml_tensor * conv_input = build_conv_state(inp, conv_states_all, qkv_mixed, conv_kernel_size, conv_channels, il);

    ggml_tensor * state = build_rs(inp, ssm_states_all, hparams.n_embd_s(), n_seqs);
    state = ggml_reshape_4d(ctx0, state, head_v_dim, head_v_dim, num_v_heads, n_seqs);
    cb(state, "state_predelta", il);

    ggml_tensor * conv_output_proper = ggml_ssm_conv(ctx0, conv_input, conv_kernel);
    cb(conv_output_proper, "conv_output_raw", il);

    ggml_tensor * conv_output_silu = ggml_silu(ctx0, conv_output_proper);
    cb(conv_output_silu, "conv_output_silu", il);

    ggml_tensor * conv_qkv_mix = conv_output_silu;

    // Calculate the total conv dimension
    int64_t qkv_dim = head_k_dim * num_k_heads * 2 + head_v_dim * num_v_heads;
    int64_t nb1_qkv = ggml_row_size(conv_qkv_mix->type, qkv_dim);

    // Extract the convolved Q, K, V from conv_output
    ggml_tensor * q_conv = ggml_view_4d(ctx0, conv_qkv_mix, head_k_dim, num_k_heads, n_seq_tokens, n_seqs,
            ggml_row_size(conv_qkv_mix->type, head_k_dim),
            nb1_qkv,
            nb1_qkv * n_seq_tokens,
            0);

    ggml_tensor * k_conv = ggml_view_4d(ctx0, conv_qkv_mix, head_k_dim, num_k_heads, n_seq_tokens, n_seqs,
            ggml_row_size(conv_qkv_mix->type, head_k_dim),
            nb1_qkv,
            nb1_qkv * n_seq_tokens,
            head_k_dim * num_k_heads * ggml_element_size(conv_qkv_mix));

    ggml_tensor * v_conv = ggml_view_4d(ctx0, conv_qkv_mix, head_v_dim, num_v_heads, n_seq_tokens, n_seqs,
            ggml_row_size(conv_qkv_mix->type, head_v_dim),
            nb1_qkv,
            nb1_qkv * n_seq_tokens,
            ggml_row_size(conv_qkv_mix->type, 2 * head_k_dim * num_k_heads));

    cb(q_conv, "q_conv", il);
    cb(k_conv, "k_conv", il);
    cb(v_conv, "v_conv", il);


    const float eps_norm = hparams.f_norm_rms_eps;

    if (n_seq_tokens == 1 && n_seqs == 1) {
        // Q and K are adjacent heads of the same conv row with equal width: normalize both in one call.
        // Each head row is still reduced by the same kernel, so the result is bitwise the same.
        ggml_tensor * qk = ggml_view_4d(ctx0, conv_qkv_mix, head_k_dim, 2 * num_k_heads, 1, 1,
                ggml_row_size(conv_qkv_mix->type, head_k_dim), nb1_qkv, nb1_qkv, 0);

        qk = build_gdn_l2_norm(ctx0, qk, eps_norm);

        q_conv = ggml_view_4d(ctx0, qk, head_k_dim, num_k_heads, 1, 1, qk->nb[1], qk->nb[2], qk->nb[3], 0);
        k_conv = ggml_view_4d(ctx0, qk, head_k_dim, num_k_heads, 1, 1, qk->nb[1], qk->nb[2], qk->nb[3],
                qk->nb[1] * num_k_heads);
    } else {
        q_conv = build_gdn_l2_norm(ctx0, q_conv, eps_norm);
        k_conv = build_gdn_l2_norm(ctx0, k_conv, eps_norm);
    }

    //q_conv = ggml_cont_4d(ctx0, q_conv, head_k_dim, num_k_heads, n_seq_tokens, n_seqs);
    //k_conv = ggml_cont_4d(ctx0, k_conv, head_k_dim, num_k_heads, n_seq_tokens, n_seqs);
    //v_conv = ggml_cont_4d(ctx0, v_conv, head_v_dim, num_v_heads, n_seq_tokens, n_seqs);

    // if head keys and value keys are different, repeat to force tensors into matching shapes
    // note: need explicit repeat only if we are not using the fused GDN.
    if (num_k_heads != num_v_heads && (!cparams.fused_gdn_ar || !cparams.fused_gdn_ch)) {
        GGML_ASSERT(num_v_heads % num_k_heads == 0);
        q_conv = ggml_repeat_4d(ctx0, q_conv, head_k_dim, num_v_heads, n_seq_tokens, n_seqs);
        k_conv = ggml_repeat_4d(ctx0, k_conv, head_k_dim, num_v_heads, n_seq_tokens, n_seqs);
    }

    cb(q_conv, "q_conv_predelta", il);
    cb(k_conv, "k_conv_predelta", il);
    cb(v_conv, "v_conv_predelta", il);

    ggml_tensor * output = build_recurrent_attn(inp, ssm_states_all, q_conv, k_conv, v_conv, gate, beta, state, il);

    // z: [head_dim, n_heads, n_tokens, n_seqs] -> [n_heads * n_tokens * n_seqs, head_dim]
    ggml_tensor * z_2d = ggml_reshape_4d(ctx0, z, head_v_dim, num_v_heads, n_seq_tokens, n_seqs);
    // Put the gate's projection ahead of the recurrent attention in the graph. Otherwise it is only reached from the
    // SILU after the norm's MUL, which splits the gated norm's RMS_NORM -> MUL -> SILU -> MUL run.
    ggml_build_forward_expand(gf, z_2d);

    // Apply gated normalization: self.norm(core_attn_out, z)
    ggml_tensor * attn_out_norm = build_norm_gated(output, model.layers[il].ssm_norm, z_2d, il);

    // Final reshape: [head_dim, n_heads, n_tokens, n_seqs] -> [n_tokens, n_seqs, n_heads * head_dim]
    ggml_tensor * final_output = ggml_reshape_3d(ctx0, attn_out_norm, head_v_dim * num_v_heads, n_seq_tokens, n_seqs);
    cb(final_output, "final_output", il);

    // Output projection
    cur = build_lora_mm(model.layers[il].ssm_out, final_output, model.layers[il].ssm_out_s);
    cb(cur, "linear_attn_out", il);

    // Reshape back to original dimensions
    cur = ggml_reshape_2d(ctx0, cur, n_embd, n_seq_tokens * n_seqs);

    return cur;
}

ggml_tensor * llama_model_qwen35::graph::build_layer_ffn(ggml_tensor * cur, const int il) {
    // Qwen3.5 does not use MoE FFN
    GGML_ASSERT(model.layers[il].ffn_gate_inp == nullptr);

    ggml_tensor * inp = cur;

    cur = qwen35_build_dense_ffn(*this, model.layers[il], inp, il);

    // Run the parallel FFN on the same input as the main FFN.
    if (model.layers[il].ffn_up_par != nullptr) {
        ggml_tensor * par = build_ffn(inp,
            model.layers[il].ffn_up_par, NULL, NULL,
            model.layers[il].ffn_gate_par, NULL, NULL,
            model.layers[il].ffn_down_par, NULL, NULL,
            NULL,
            LLM_FFN_SILU, LLM_FFN_PAR, il);
        cb(par, "ffn_par_out", il);
        cur = ggml_add(ctx0, cur, par);
    }

    cb(cur, "ffn_out", il);

    return cur;
}

// LLM_GRAPH_TYPE_DECODER_MTP draft head for Qwen3.5/3.6 dense series
llama_model_qwen35::graph_mtp::graph_mtp(const llama_model & model, const llm_graph_params & params)
    : llm_graph_context(params) {
    GGML_ASSERT(hparams.n_layer_nextn > 0 && "QWEN35 MTP requires n_layer_nextn > 0");
    GGML_ASSERT(hparams.n_layer_nextn == 1 && "QWEN35 MTP currently only supports a single MTP block");

    const int64_t n_embd_head = hparams.n_embd_head_v();
    GGML_ASSERT(n_embd_head == hparams.n_embd_head_k());

    // hparams.n_layer includes both main model layers and MTP layers. The MTP
    // layer is stored immediately after the main layers in model.layers[].
    const int il = hparams.n_layer();
    const auto & layer = model.layers[il];

    GGML_ASSERT(layer.nextn.eh_proj && "MTP block missing nextn.eh_proj");
    GGML_ASSERT(layer.nextn.enorm   && "MTP block missing nextn.enorm");
    GGML_ASSERT(layer.nextn.hnorm   && "MTP block missing nextn.hnorm");

    int sections[4];
    std::copy(std::begin(hparams.rope_sections), std::begin(hparams.rope_sections) + 4, sections);

    // TODO: extract in a common llm_graph_context::build_inp_embd_h()
    auto inp = std::make_unique<llm_graph_input_embd_h>(hparams.n_embd);

    inp->tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
    ggml_set_input(inp->tokens);

    inp->embd = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, hparams.n_embd_inp(), n_tokens);
    ggml_set_input(inp->embd);

    // TODO: make static using `ggml_build_forward_select()`
    //       see llm_graph_context::build_inp_embd() for reference
    ggml_tensor * tok_embd;
    if (ubatch.token) {
        ggml_tensor * tok_embd_w = layer.nextn.embed_tokens ? layer.nextn.embed_tokens : model.tok_embd;

        tok_embd = ggml_get_rows(ctx0, tok_embd_w, inp->tokens);
        tok_embd = build_hadamard_inverse(tok_embd_w, tok_embd);
    } else {
        tok_embd = inp->embd;
    }
    cb(tok_embd, "mtp_tok_embd", il);

    inp->h = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, hparams.n_embd, n_tokens);
    ggml_set_input(inp->h);
    ggml_set_name(inp->h, "mtp_h_input");

    ggml_tensor * h_embd = inp->h;

    res->add_input(std::move(inp));

    ggml_tensor * inp_pos     = build_inp_pos();
    ggml_tensor * inp_out_ids = build_inp_out_ids();

    auto * inp_attn = build_attn_inp_kv();

    const float kq_scale = hparams.f_attention_scale == 0.0f
            ? 1.0f / sqrtf(float(n_embd_head)) : hparams.f_attention_scale;

    // chained drafting: rows 1..n-1 take their inputs from the previous row's
    // in-graph argmax and hidden state, so one decode drafts n_tokens tokens
    if (params.cparams.mtp_chain && ubatch.n_seqs_unq == 1 && ubatch.token) {
        const auto * mctx_kv = static_cast<const llama_kv_cache_context *>(mctx);

        // per-step causal masks: row j of the stock kq mask (the mask builder pads
        // masks to exactly n_tokens rows, so plain row views work)
        ggml_tensor * kq_mask = inp_attn->get_kq_mask();
        const int64_t n_kv = kq_mask->ne[0];

        ggml_tensor * tok_embd_w = layer.nextn.embed_tokens ? layer.nextn.embed_tokens : model.tok_embd;

        ggml_tensor * k_idxs = inp_attn->get_k_idxs();
        ggml_tensor * v_idxs = inp_attn->get_v_idxs();

        // normalize and project the token/hidden inputs into the block input
        // (norm -> eh_proj); rows are independent through this projection
        auto build_proj = [&](ggml_tensor * tok_in, ggml_tensor * h_in) -> ggml_tensor * {
            ggml_tensor * h_norm_b = build_norm(h_in, layer.nextn.hnorm, nullptr, LLM_NORM_RMS, il);
            ggml_tensor * e_norm_b = build_norm(tok_in, layer.nextn.enorm, nullptr, LLM_NORM_RMS, il);

            return build_lora_mm(layer.nextn.eh_proj, ggml_concat(ctx0, e_norm_b, h_norm_b, 0), layer.nextn.eh_proj_s);
        };

        // one MTP block over `width` projected rows starting at batch row `row0`;
        // returns the post-ffn hidden state. The K/V stores are expanded, so a
        // caller that only needs the rows' cache side effects can ignore the result.
        auto build_block = [&](ggml_tensor * cur_in, int64_t row0, int64_t width) -> ggml_tensor * {
            ggml_tensor * cur_b = cur_in;

            ggml_tensor * inpSA_b = cur_b;

            cur_b = build_norm(cur_b, layer.attn_norm, nullptr, LLM_NORM_RMS, il);

            ggml_tensor * Qfull_b = nullptr;
            ggml_tensor * K_b     = nullptr;
            ggml_tensor * V_b     = nullptr;
            qwen35_build_qkv_rows(*this, layer, cur_b, width, Qfull_b, K_b, V_b, il);

            ggml_tensor * Q_b = ggml_view_3d(ctx0, Qfull_b,
                    n_embd_head, n_head, width,
                    ggml_element_size(Qfull_b) * n_embd_head * 2,
                    Qfull_b->nb[1],
                    0);
            Q_b = build_norm(Q_b, layer.attn_q_norm, nullptr, LLM_NORM_RMS, il);

            ggml_tensor * gate_b = ggml_view_3d(ctx0, Qfull_b,
                    n_embd_head, n_head, width,
                    ggml_element_size(Qfull_b) * n_embd_head * 2,
                    Qfull_b->nb[1],
                    ggml_element_size(Qfull_b) * n_embd_head);
            gate_b = ggml_cont_2d(ctx0, gate_b, n_embd_head * n_head, width);

            K_b = build_norm(K_b, layer.attn_k_norm, nullptr, LLM_NORM_RMS, il);

            // M-RoPE positions are section-major: [dim0 x n_tokens, dim1 x n_tokens, ...]
            ggml_tensor * pos_b = ggml_cont(ctx0, ggml_view_2d(ctx0, inp_pos, width, 4,
                    (size_t) n_tokens*inp_pos->nb[0], (size_t) row0*inp_pos->nb[0]));
            pos_b = ggml_reshape_1d(ctx0, pos_b, 4*width);

            Q_b = ggml_rope_multi(ctx0, Q_b, pos_b, nullptr,
                    n_rot, sections, rope_type, n_ctx_orig, freq_base, freq_scale,
                    ext_factor, attn_factor, beta_fast, beta_slow);
            K_b = ggml_rope_multi(ctx0, K_b, pos_b, nullptr,
                    n_rot, sections, rope_type, n_ctx_orig, freq_base, freq_scale,
                    ext_factor, attn_factor, beta_fast, beta_slow);

            ggml_build_forward_expand(gf, Q_b);
            ggml_build_forward_expand(gf, V_b);
            ggml_build_forward_expand(gf, K_b);

            // store these rows' K/V so later rows attend to them through the cache
            ggml_tensor * k_idx_b = ggml_view_1d(ctx0, k_idxs, width, row0*k_idxs->nb[0]);
            // the V cache is transposed without flash attention, making v_idxs
            // per-head (n_embd_gqa rows per token, contiguous); k_idxs is always
            // per-token. scale the view to the actual per-token stride.
            const int64_t v_stride = v_idxs->ne[0] / n_tokens;
            ggml_tensor * v_idx_b = ggml_view_1d(ctx0, v_idxs, width*v_stride, row0*v_stride*v_idxs->nb[0]);
            ggml_build_forward_expand(gf, mctx_kv->cpy_k(ctx0, K_b, k_idx_b, il));
            ggml_build_forward_expand(gf, mctx_kv->cpy_v(ctx0, V_b, v_idx_b, il));

            ggml_tensor * k_view = mctx_kv->get_k(ctx0, il);
            ggml_tensor * v_view = mctx_kv->get_v(ctx0, il);

            ggml_tensor * mask_b = ggml_view_2d(ctx0, kq_mask, n_kv, width, kq_mask->nb[1], (size_t) row0*kq_mask->nb[1]);

            cur_b = build_attn_mha(Q_b, k_view, v_view, nullptr, mask_b, nullptr, nullptr, 0, kq_scale, il);

            cur_b = ggml_mul(ctx0, cur_b, ggml_sigmoid(ctx0, gate_b));
            cur_b = build_lora_mm(layer.wo, cur_b, layer.wo_s);

            cur_b = ggml_add(ctx0, cur_b, inpSA_b);

            ggml_tensor * ffn_res_b = cur_b;
            cur_b = build_norm(cur_b, layer.attn_post_norm, nullptr, LLM_NORM_RMS, il);

            cur_b = qwen35_build_dense_ffn(*this, layer, cur_b, il);

            cur_b = ggml_add(ctx0, cur_b, ffn_res_b);

            return cur_b;
        };

        // leading rows without outputs are deferred catch-up rows carrying real batch
        // inputs; they only contribute their K/V. The chain starts at the first output row.
        int64_t n_catchup = 0;
        while (n_catchup < n_tokens && ubatch.output && ubatch.output[n_catchup] == 0) {
            n_catchup++;
        }
        const int64_t n_chain = n_tokens - n_catchup;
        GGML_ASSERT(n_chain >= 1);

        // project the whole ubatch in one pass, exactly like the stock path: the
        // host-buffer inputs must reach split ops as full leaf tensors, not views.
        // Slices of the projected result are sched-allocated and safe to split.
        ggml_tensor * proj_all = build_proj(tok_embd, h_embd);

        if (n_catchup > 0) {
            ggml_tensor * proj_c = ggml_view_2d(ctx0, proj_all, proj_all->ne[0], n_catchup, proj_all->nb[1], 0);
            build_block(proj_c, 0, n_catchup);
        }

        ggml_tensor * proj_cur = ggml_view_2d(ctx0, proj_all, proj_all->ne[0], 1, proj_all->nb[1], (size_t) n_catchup*proj_all->nb[1]);

        ggml_tensor * logits_all = nullptr;
        ggml_tensor * h_all      = nullptr;

        for (int64_t j = 0; j < n_chain; ++j) {
            ggml_tensor * cur_j = build_block(proj_cur, n_catchup + j, 1);

            ggml_tensor * head_norm_w2 = layer.nextn.shared_head_norm
                    ? layer.nextn.shared_head_norm
                    : model.output_norm;
            ggml_tensor * h_next_j = build_norm(cur_j, head_norm_w2, nullptr, LLM_NORM_RMS, -1);

            ggml_tensor * head_w2 = layer.nextn.shared_head_head ? layer.nextn.shared_head_head : model.output;
            ggml_tensor * head_s2 = layer.nextn.shared_head_head ? layer.nextn.shared_head_head_s : model.output_s;

            static const int64_t n_sub_env = [] {
                const char * env = getenv("LLAMA_SPEC_CHAIN_SUB");
                return env != nullptr ? atoll(env) : 32768;
            }();

            ggml_tensor * logits_j;
            if (n_sub_env > 0 && n_sub_env < head_w2->ne[1] &&
                    !(hadamard_rotations && hadamard_rotations->count(head_w2))) {
                ggml_tensor * head_sub = ggml_view_2d(ctx0, head_w2,
                        head_w2->ne[0], n_sub_env, head_w2->nb[1], 0);
                logits_j = ggml_mul_mat(ctx0, head_sub, h_next_j);
                if (head_s2 != nullptr) {
                    logits_j = ggml_mul(ctx0, logits_j, head_s2);
                }
            } else {
                logits_j = build_lora_mm(head_w2, h_next_j, head_s2);
            }

            ggml_tensor * id_j = ggml_argmax(ctx0, logits_j);
            ggml_tensor * probs_j = ggml_soft_max(ctx0, logits_j);
            ggml_tensor * p_j = ggml_get_rows(ctx0,
                    ggml_reshape_2d(ctx0, probs_j, 1, probs_j->ne[0]), id_j);
            p_j = ggml_reshape_2d(ctx0, p_j, 1, 1);
            ggml_tensor * id_f = ggml_cast(ctx0, ggml_reshape_2d(ctx0, id_j, 1, 1), GGML_TYPE_F32);
            ggml_tensor * out_j = ggml_concat(ctx0, id_f, p_j, 0);

            logits_all = logits_all == nullptr ? out_j : ggml_concat(ctx0, logits_all, out_j, 1);
            h_all      = h_all      == nullptr ? h_next_j : ggml_concat(ctx0, h_all, h_next_j, 1);

            if (j + 1 < n_chain) {
                ggml_tensor * tok_j = ggml_get_rows(ctx0, tok_embd_w, id_j);
                tok_j = build_hadamard_inverse(tok_embd_w, tok_j);
                proj_cur = build_proj(tok_j, h_next_j);
            }
        }

        cb(h_all, "h_nextn", -1);
        res->t_h_nextn = h_all;
        ggml_build_forward_expand(gf, h_all);

        ggml_build_forward_expand(gf, ggml_view_1d(ctx0, inp_out_ids, inp_out_ids->ne[0], 0));

        cb(logits_all, "result_output", -1);
        res->t_logits = logits_all;
        ggml_build_forward_expand(gf, logits_all);

        return;
    }

    ggml_tensor * h_norm = build_norm(h_embd, layer.nextn.hnorm, nullptr, LLM_NORM_RMS, il);
    cb(h_norm, "mtp_hnorm", il);

    ggml_tensor * e_norm = build_norm(tok_embd, layer.nextn.enorm, nullptr, LLM_NORM_RMS, il);
    cb(e_norm, "mtp_enorm", il);

    ggml_tensor * concat = ggml_concat(ctx0, e_norm, h_norm, /*dim=*/ 0);
    cb(concat, "mtp_concat", il);

    ggml_tensor * cur = build_lora_mm(layer.nextn.eh_proj, concat, layer.nextn.eh_proj_s);
    cb(cur, "mtp_eh_proj", il);

    ggml_tensor * inpSA = cur;

    cur = build_norm(cur, layer.attn_norm, nullptr, LLM_NORM_RMS, il);
    cb(cur, "mtp_attn_norm", il);

    // MTP-S1/S1-EXT: a catch-up eval has no output rows, so its hidden states are discarded and
    // only the K/V write is needed. The whole attention output, the FFN and the head chain are
    // dead work there. Default off: the lane is unchanged unless QWEN35_MTP_KV_ONLY is set.
    static const bool mtp_kv_only = getenv("QWEN35_MTP_KV_ONLY") != nullptr && atoi(getenv("QWEN35_MTP_KV_ONLY")) != 0;
    const bool skip_ffn = mtp_kv_only && inp_out_ids != nullptr && inp_out_ids->ne[0] == 0;

    if (skip_ffn) {
        // build only the K/V half, with build_attn's own rot + store ops (llama-graph.cpp),
        // so the cache bytes are identical to the full path
        ggml_tensor * Kcur = build_lora_mm(layer.wk, cur, layer.wk_s);
        ggml_tensor * Vcur = build_lora_mm(layer.wv, cur, layer.wv_s);
        if (layer.wk_b) {
            Kcur = ggml_add(ctx0, Kcur, layer.wk_b);
        }
        if (layer.wv_b) {
            Vcur = ggml_add(ctx0, Vcur, layer.wv_b);
        }
        Kcur = ggml_reshape_3d(ctx0, Kcur, n_embd_head, n_head_kv, n_tokens);
        Vcur = ggml_reshape_3d(ctx0, Vcur, n_embd_head, n_head_kv, n_tokens);
        Kcur = build_norm(Kcur, layer.attn_k_norm, nullptr, LLM_NORM_RMS, il);
        cb(Kcur, "mtp_Kcur_normed", il);
        Kcur = ggml_rope_multi(ctx0, Kcur, inp_pos, nullptr,
                n_rot, sections, rope_type, n_ctx_orig, freq_base, freq_scale,
                ext_factor, attn_factor, beta_fast, beta_slow);

        if (inp_attn->self_k_rot) {
            Kcur = llama_mul_mat_hadamard(ctx0, Kcur, inp_attn->self_k_rot);
        }
        if (inp_attn->self_v_rot) {
            Vcur = llama_mul_mat_hadamard(ctx0, Vcur, inp_attn->self_v_rot);
        }
        // k expanded after v, as in build_attn, to keep the rope-into-cache fusion
        ggml_build_forward_expand(gf, Vcur);
        ggml_build_forward_expand(gf, Kcur);
        ggml_build_forward_expand(gf, inp_attn->mctx->cpy_k(ctx0, Kcur, inp_attn->get_k_idxs(), il));
        ggml_build_forward_expand(gf, inp_attn->mctx->cpy_v(ctx0, Vcur, inp_attn->get_v_idxs(), il));
        ggml_build_forward_expand(gf, ggml_view_1d(ctx0, inp_attn->get_kq_mask(), inp_attn->get_kq_mask()->ne[0], 0));

        cur = inpSA;
        cb(cur, "mtp_kv_only", il);
    } else {

    auto [Qcur_full, Kcur, Vcur] = build_qkv(layer, cur,
            n_embd_head * 2, n_head,
            n_embd_head,     n_head_kv,
            n_embd_head,     n_head_kv,
            il, false);
    cb(Qcur_full, "mtp_Qcur_full", il);

    ggml_tensor * Qcur = ggml_view_3d(ctx0, Qcur_full,
            n_embd_head, n_head, n_tokens,
            ggml_element_size(Qcur_full) * n_embd_head * 2,
            ggml_element_size(Qcur_full) * n_embd_head * 2 * n_head,
            0);
    Qcur = build_norm(Qcur, layer.attn_q_norm, nullptr, LLM_NORM_RMS, il);
    cb(Qcur, "mtp_Qcur_normed", il);

    ggml_tensor * gate = ggml_view_3d(ctx0, Qcur_full,
            n_embd_head, n_head, n_tokens,
            ggml_element_size(Qcur_full) * n_embd_head * 2,
            ggml_element_size(Qcur_full) * n_embd_head * 2 * n_head,
            ggml_element_size(Qcur_full) * n_embd_head);
    gate = ggml_cont_2d(ctx0, gate, n_embd_head * n_head, n_tokens);
    cb(gate, "mtp_gate", il);

    Kcur = ggml_reshape_3d(ctx0, Kcur, n_embd_head, n_head_kv, n_tokens);
    Kcur = build_norm(Kcur, layer.attn_k_norm, nullptr, LLM_NORM_RMS, il);
    cb(Kcur, "mtp_Kcur_normed", il);

    Vcur = ggml_reshape_3d(ctx0, Vcur, n_embd_head, n_head_kv, n_tokens);
    cb(Vcur, "mtp_Vcur", il);

    Qcur = ggml_rope_multi(ctx0, Qcur, inp_pos, nullptr,
            n_rot, sections, rope_type, n_ctx_orig, freq_base, freq_scale,
            ext_factor, attn_factor, beta_fast, beta_slow);
    Kcur = ggml_rope_multi(ctx0, Kcur, inp_pos, nullptr,
            n_rot, sections, rope_type, n_ctx_orig, freq_base, freq_scale,
            ext_factor, attn_factor, beta_fast, beta_slow);

    cur = build_attn(inp_attn,
            nullptr, nullptr, nullptr,
            Qcur, Kcur, Vcur, nullptr, nullptr, nullptr, kq_scale, il);
    cb(cur, "mtp_attn_pregate", il);

    cur = ggml_mul(ctx0, cur, ggml_sigmoid(ctx0, gate));
    cur = build_lora_mm(layer.wo, cur, layer.wo_s);
    cb(cur, "mtp_attn_out", il);

    cur = ggml_add(ctx0, cur, inpSA);
    cb(cur, "mtp_attn_residual", il);

    ggml_tensor * ffn_residual = cur;

    cur = build_norm(cur, layer.attn_post_norm, nullptr, LLM_NORM_RMS, il);
    cb(cur, "mtp_attn_post_norm", il);

    cur = qwen35_build_dense_ffn(*this, layer, cur, il);
    cb(cur, "mtp_ffn_out", il);

    cur = ggml_add(ctx0, cur, ffn_residual);
    cb(cur, "mtp_post_ffn", il);

    }

    ggml_tensor * head_norm_w = layer.nextn.shared_head_norm
            ? layer.nextn.shared_head_norm
            : model.output_norm;
    GGML_ASSERT(head_norm_w && "QWEN35 MTP: missing both nextn.shared_head_norm and output_norm");
    cur = build_norm(cur, head_norm_w, nullptr, LLM_NORM_RMS, -1);

    cb(cur, "h_nextn", -1);
    res->t_h_nextn = cur;

    cur = ggml_get_rows(ctx0, cur, inp_out_ids);
    cb(cur, "mtp_shared_head_norm", -1);

    ggml_tensor * head_w = layer.nextn.shared_head_head ? layer.nextn.shared_head_head : model.output;
    ggml_tensor * head_s = layer.nextn.shared_head_head ? layer.nextn.shared_head_head_s : model.output_s;
    GGML_ASSERT(head_w && "QWEN35 MTP: missing LM head (nextn.shared_head_head or model.output)");
    // draft-only vocabulary shortlist (when the context carries a map): score only the
    // shortlisted head rows; the backend sampler maps its picks back to token ids
    ggml_tensor * logits = build_draft_vocab_logits(head_w, head_s, cur);
    cur = logits ? logits : build_lora_mm(head_w, cur, head_s);
    cb(cur, "result_output", -1);

    res->t_logits = cur;
    ggml_build_forward_expand(gf, cur);
}
