#ifndef __SD_MODEL_DIFFUSION_SOLSTICE_HPP__
#define __SD_MODEL_DIFFUSION_SOLSTICE_HPP__

// Solstice 62M (https://huggingface.co/ThalisAI/solstice-62m-pixel-art): a 32x32 RGBA
// pixel-art generator that denoises pixels directly (no VAE) with rectified flow.
//
// Layout: a 32x32 conv stem, a 16x16 DiT encoder, an 8x8 weight-tied DiT core that runs
// `core_loops` times, a 16x16 DiT decoder that runs `dec_loops` times, 32x32 DiT blocks
// over every pixel and a conv head. Each loop pass adds a learned embedding to the
// conditioning. Every DiT block has gated AdaLN self-attention with 2-D rotary
// embeddings, gated cross-attention to the text tokens and a SwiGLU MLP.
//
// The head predicts the clean sprite and the runner returns the velocity
// (x_t - x0) / max(t, 0.05), as the reference does. Regular (teacher) checkpoints take
// the previous guided x0 estimate as 4 extra input channels (self-conditioning, zeros on
// the first evaluation). Turbo and Guidance checkpoints are guidance-distilled: they take
// the guidance scale as an input and run without self-conditioning feedback.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "core/ggml_extend.h"
#include "core/ggml_runner.h"
#include "core/util.h"
#include "dgl/diagnostic.h"
#include "model/common/ggml_block.hpp"
#include "model/diffusion/model.hpp"
#include "model_loader.h"

namespace Solstice {

    constexpr int SOLSTICE_GRAPH_SIZE   = 16384;
    constexpr int64_t TIME_EMBED_DIM    = 256;
    constexpr int64_t GROUP_NORM_GROUPS = 8;
    constexpr float GROUP_NORM_EPS      = 1e-5f;
    constexpr float RMS_NORM_EPS        = 1e-6f;
    constexpr float ROPE_BASE           = 10000.f;
    constexpr float TIME_MAX_PERIOD     = 10000.f;
    constexpr float VELOCITY_TIME_FLOOR = 0.05f;
    constexpr int64_t IMAGE_SIZE        = 32;
    constexpr int64_t OUTER_SIZE        = IMAGE_SIZE / 2;
    constexpr int64_t CORE_SIZE         = OUTER_SIZE / 2;
    constexpr float SCHEDULE_TIME_SCALE = 1000.f;  // DGL passes t * 1000; the model reads t in [0, 1]

    struct SolsticeConfig {
        int64_t channels     = 4;
        int64_t in_channels  = 8;
        int64_t text_dim     = 2304;
        int64_t cond_dim     = 384;
        int64_t stem         = 128;
        int64_t outer_dim    = 384;
        int64_t core_dim     = 384;
        int64_t outer_heads  = 6;
        int64_t core_heads   = 6;
        int64_t pix_heads    = 4;
        int64_t outer_hidden = 1152;
        int64_t core_hidden  = 1024;
        int64_t pix_hidden   = 384;
        int outer_blocks     = 4;
        int core_blocks      = 8;
        int pix_blocks       = 2;
        int core_loops       = 3;
        int dec_loops        = 2;
        bool pooled_text     = true;
        bool guidance_input  = false;

        bool self_conditioning() const { return in_channels == 2 * channels && !guidance_input; }

        static int count_blocks(const String2TensorStorage& weights, const std::string& p, const std::string& name) {
            int n = 0;
            while (weights.count(p + name + "." + std::to_string(n) + ".ada.weight"))
                ++n;
            return n;
        }

        static SolsticeConfig detect_from_weights(const String2TensorStorage& weights, const std::string& prefix) {
            const std::string p = prefix.empty() ? "" : prefix + ".";
            auto storage        = [&](const std::string& name) -> const TensorStorage& {
                auto it = weights.find(p + name);
                if (it == weights.end())
                    throw std::runtime_error("not a Solstice checkpoint (missing '" + p + name + "')");
                return it->second;
            };
            SolsticeConfig c;
            // ggml order: Linear weights are [in, out]; conv weights are [kw, kh, in, out].
            c.in_channels  = storage("stem_conv.weight").ne[2];
            c.stem         = storage("stem_conv.weight").ne[3];
            c.channels     = storage("out_conv.weight").ne[3];
            c.outer_dim    = storage("down_32.weight").ne[3];
            c.core_dim     = storage("down_16.weight").ne[3];
            c.cond_dim     = storage("time_mlp.0.weight").ne[1];
            c.text_dim     = storage("text_proj_outer.weight").ne[0];
            c.outer_blocks = count_blocks(weights, p, "outer_encoder");
            c.core_blocks  = count_blocks(weights, p, "bottleneck");
            c.pix_blocks   = count_blocks(weights, p, "pix_blocks");
            if (c.outer_blocks == 0 || c.core_blocks == 0)
                throw std::runtime_error("Solstice checkpoint has no DiT blocks");
            if (weights.count(p + "bottleneck.0.ada_A.weight"))
                throw std::runtime_error("low-rank AdaLN Solstice checkpoints are not supported");
            c.outer_hidden = storage("outer_encoder.0.mlp.w3.weight").ne[0];
            c.core_hidden  = storage("bottleneck.0.mlp.w3.weight").ne[0];
            c.outer_heads  = c.outer_dim / storage("outer_encoder.0.self_attn.q_norm.weight").ne[0];
            c.core_heads   = c.core_dim / storage("bottleneck.0.self_attn.q_norm.weight").ne[0];
            if (c.pix_blocks > 0) {
                c.pix_hidden = storage("pix_blocks.0.mlp.w3.weight").ne[0];
                c.pix_heads  = c.stem / storage("pix_blocks.0.self_attn.q_norm.weight").ne[0];
            }
            auto loops = [&](const std::string& name) {
                auto it = weights.find(p + name);
                return it == weights.end() ? 1 : static_cast<int>(it->second.ne[1]);
            };
            c.core_loops     = loops("loop_emb.weight");
            c.dec_loops      = loops("dec_loop_emb.weight");
            c.pooled_text    = weights.count(p + "pool_mlp.0.weight") > 0;
            c.guidance_input = weights.count(p + "w_mlp.0.weight") > 0;
            if (c.in_channels != c.channels && c.in_channels != 2 * c.channels)
                throw std::runtime_error("unexpected Solstice stem input channels");
            return c;
        }
    };

    // [cos(t * f_i), sin(t * f_i)] with f_i = max_period^(-i / half), t in [0, 1].
    inline sd::Tensor<float> make_time_embedding(float t, int64_t dim = TIME_EMBED_DIM) {
        const int64_t half = dim / 2;
        sd::Tensor<float> out({dim, 1, 1});
        for (int64_t i = 0; i < half; ++i) {
            const float freq                   = 1.f / std::pow(TIME_MAX_PERIOD, static_cast<float>(i) / static_cast<float>(half));
            const float angle                  = t * freq;
            out[static_cast<size_t>(i)]        = std::cos(angle);
            out[static_cast<size_t>(half + i)] = std::sin(angle);
        }
        return out;
    }

    // 2-D rotary tables for a row-major h x w grid: [head_dim / 4, 1, h * w, 1] each for the
    // row and column angles. The first half of a head rotates by the row, the second by the
    // column, each with rotate-half pairing.
    struct RopeTables {
        sd::Tensor<float> cos_row, sin_row, cos_col, sin_col;
    };

    inline RopeTables make_rope_tables(int64_t h, int64_t w, int64_t head_dim) {
        const int64_t pair = head_dim / 4;
        const int64_t n    = h * w;
        RopeTables r{sd::Tensor<float>({pair, 1, n, 1}), sd::Tensor<float>({pair, 1, n, 1}),
                     sd::Tensor<float>({pair, 1, n, 1}), sd::Tensor<float>({pair, 1, n, 1})};
        for (int64_t token = 0; token < n; ++token) {
            const double row = static_cast<double>(token / w);
            const double col = static_cast<double>(token % w);
            for (int64_t i = 0; i < pair; ++i) {
                const double inv = 1.0 / std::pow(static_cast<double>(ROPE_BASE), static_cast<double>(i) / static_cast<double>(pair));
                const size_t idx = static_cast<size_t>(token * pair + i);
                r.cos_row[idx]   = static_cast<float>(std::cos(row * inv));
                r.sin_row[idx]   = static_cast<float>(std::sin(row * inv));
                r.cos_col[idx]   = static_cast<float>(std::cos(col * inv));
                r.sin_col[idx]   = static_cast<float>(std::sin(col * inv));
            }
        }
        return r;
    }

    struct RopeInputs {
        ggml_tensor *cos_row = nullptr, *sin_row = nullptr, *cos_col = nullptr, *sin_col = nullptr;
    };

    // Conv weights keep their stored type: the checkpoints ship f32, and the binary alpha
    // channel is sensitive to f16 rounding in the stem and head.
    class SolsticeConv2d : public Conv2d {
    protected:
        void init_params(ggml_context* ctx, const String2TensorStorage& tensor_storage_map = {}, const std::string prefix = "") override {
            this->prefix     = prefix;
            ggml_type wtype  = get_type(prefix + "weight", tensor_storage_map, GGML_TYPE_F16);
            params["weight"] = ggml_new_tensor_4d(ctx, wtype, kernel_size.second, kernel_size.first, in_channels, out_channels);
            if (bias)
                params["bias"] = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, out_channels);
        }

    public:
        SolsticeConv2d(int64_t in_channels, int64_t out_channels, int kernel, int stride = 1, int padding = 0)
            : Conv2d(in_channels, out_channels, {kernel, kernel}, {stride, stride}, {padding, padding}) {}
    };

    static ggml_tensor* chunk(GGMLRunnerContext* ctx, ggml_tensor* x, int64_t size, int index) {
        // x: [n * size, 1, 1] -> the index-th [size, 1, 1] slice
        return ggml_view_3d(ctx->ggml_ctx, x, size, 1, 1, x->nb[1], x->nb[2], static_cast<size_t>(index) * size * x->nb[0]);
    }

    static ggml_tensor* to_tokens(GGMLRunnerContext* ctx, ggml_tensor* x) {
        // [W, H, C, 1] -> [C, H * W, 1], token index = y * W + x
        auto g = ctx->ggml_ctx;
        x      = ggml_reshape_3d(g, x, x->ne[0] * x->ne[1], x->ne[2], 1);
        return ggml_cont(g, ggml_transpose(g, x));
    }

    static ggml_tensor* to_image(GGMLRunnerContext* ctx, ggml_tensor* x, int64_t size) {
        // [C, size * size, 1] -> [size, size, C, 1]
        auto g = ctx->ggml_ctx;
        x      = ggml_cont(g, ggml_transpose(g, x));
        return ggml_reshape_4d(g, x, size, size, x->ne[1], 1);
    }

    struct ConvResBlock : public GGMLBlock {
        int64_t ch;

        ConvResBlock(int64_t ch, int64_t cond_dim)
            : ch(ch) {
            blocks["norm"] = std::make_shared<GroupNorm>(GROUP_NORM_GROUPS, ch, GROUP_NORM_EPS);
            blocks["ada"]  = std::make_shared<Linear>(cond_dim, 2 * ch);
            blocks["conv"] = std::make_shared<SolsticeConv2d>(ch, ch, 3, 1, 1);
        }

        ggml_tensor* forward(GGMLRunnerContext* ctx, ggml_tensor* x, ggml_tensor* cond) {
            auto g     = ctx->ggml_ctx;
            auto mod   = std::dynamic_pointer_cast<Linear>(blocks["ada"])->forward(ctx, cond);  // [2ch, 1, 1]
            auto scale = ggml_reshape_4d(g, ggml_cont(g, chunk(ctx, mod, ch, 0)), 1, 1, ch, 1);
            auto shift = ggml_reshape_4d(g, ggml_cont(g, chunk(ctx, mod, ch, 1)), 1, 1, ch, 1);
            auto h     = std::dynamic_pointer_cast<GroupNorm>(blocks["norm"])->forward(ctx, x);
            h          = ggml_silu(g, ggml_ext_modulate(ctx, h, shift, scale));
            h          = std::dynamic_pointer_cast<SolsticeConv2d>(blocks["conv"])->forward(ctx, h);
            return ggml_add(g, x, h);
        }
    };

    static ggml_tensor* apply_rope(GGMLRunnerContext* ctx, ggml_tensor* x, const RopeInputs& rope) {
        // x: [head_dim, heads, n, 1]
        auto g             = ctx->ggml_ctx;
        const int64_t pair = x->ne[0] / 4;
        auto quarter       = [&](int i) {
            return ggml_cont(g, ggml_view_4d(g, x, pair, x->ne[1], x->ne[2], x->ne[3], x->nb[1], x->nb[2], x->nb[3], static_cast<size_t>(i) * pair * x->nb[0]));
        };
        auto rotate = [&](ggml_tensor* a, ggml_tensor* b, ggml_tensor* cos, ggml_tensor* sin) {
            auto lo = ggml_sub(g, ggml_mul(g, a, cos), ggml_mul(g, b, sin));
            auto hi = ggml_add(g, ggml_mul(g, a, sin), ggml_mul(g, b, cos));
            return ggml_concat(g, lo, hi, 0);
        };
        auto row = rotate(quarter(0), quarter(1), rope.cos_row, rope.sin_row);
        auto col = rotate(quarter(2), quarter(3), rope.cos_col, rope.sin_col);
        return ggml_concat(g, row, col, 0);
    }

    struct SelfAttention : public GGMLBlock {
        int64_t dim, heads, head_dim;

        SelfAttention(int64_t dim, int64_t heads)
            : dim(dim), heads(heads), head_dim(dim / heads) {
            blocks["qkv"]    = std::make_shared<Linear>(dim, 3 * dim, false);
            blocks["proj"]   = std::make_shared<Linear>(dim, dim, false);
            blocks["q_norm"] = std::make_shared<RMSNorm>(head_dim, RMS_NORM_EPS);
            blocks["k_norm"] = std::make_shared<RMSNorm>(head_dim, RMS_NORM_EPS);
        }

        ggml_tensor* forward(GGMLRunnerContext* ctx, ggml_tensor* x, const RopeInputs& rope) {
            auto g          = ctx->ggml_ctx;
            const int64_t n = x->ne[1];
            auto qkv        = std::dynamic_pointer_cast<Linear>(blocks["qkv"])->forward(ctx, x);  // [3d, n, 1]
            auto slice      = [&](int i) {
                auto t = ggml_cont(g, ggml_view_3d(g, qkv, dim, n, 1, qkv->nb[1], qkv->nb[2], static_cast<size_t>(i) * dim * qkv->nb[0]));
                return ggml_reshape_4d(g, t, head_dim, heads, n, 1);
            };
            auto q = std::dynamic_pointer_cast<RMSNorm>(blocks["q_norm"])->forward(ctx, slice(0));
            auto k = std::dynamic_pointer_cast<RMSNorm>(blocks["k_norm"])->forward(ctx, slice(1));
            auto v = slice(2);
            q      = ggml_reshape_3d(g, apply_rope(ctx, q, rope), dim, n, 1);
            k      = ggml_reshape_3d(g, apply_rope(ctx, k, rope), dim, n, 1);
            v      = ggml_reshape_3d(g, v, dim, n, 1);
            auto o = ggml_ext_attention_ext(ctx, q, k, v, heads, nullptr, false, ctx->attn_type);
            return std::dynamic_pointer_cast<Linear>(blocks["proj"])->forward(ctx, o);
        }
    };

    struct CrossAttention : public GGMLBlock {
        int64_t dim, heads, head_dim;

        CrossAttention(int64_t dim, int64_t heads)
            : dim(dim), heads(heads), head_dim(dim / heads) {
            for (const char* name : {"q", "k", "v", "proj"})
                blocks[name] = std::make_shared<Linear>(dim, dim, false);
            blocks["q_norm"] = std::make_shared<RMSNorm>(head_dim, RMS_NORM_EPS);
            blocks["k_norm"] = std::make_shared<RMSNorm>(head_dim, RMS_NORM_EPS);
        }

        ggml_tensor* forward(GGMLRunnerContext* ctx, ggml_tensor* x, ggml_tensor* context) {
            auto g          = ctx->ggml_ctx;
            const int64_t n = x->ne[1], m = context->ne[1];
            auto linear = [&](const char* name, ggml_tensor* in) { return std::dynamic_pointer_cast<Linear>(blocks[name])->forward(ctx, in); };
            auto norm   = [&](const char* name, ggml_tensor* in, int64_t len) {
                auto heads_view = ggml_reshape_4d(g, in, head_dim, heads, len, 1);
                return ggml_reshape_3d(g, std::dynamic_pointer_cast<RMSNorm>(blocks[name])->forward(ctx, heads_view), dim, len, 1);
            };
            auto q = norm("q_norm", linear("q", x), n);
            auto k = norm("k_norm", linear("k", context), m);
            auto v = linear("v", context);
            auto o = ggml_ext_attention_ext(ctx, q, k, v, heads, nullptr, false, ctx->attn_type);
            return linear("proj", o);
        }
    };

    struct SwiGLU : public GGMLBlock {
        int64_t hidden;

        SwiGLU(int64_t dim, int64_t hidden)
            : hidden(hidden) {
            blocks["w12"] = std::make_shared<Linear>(dim, 2 * hidden);
            blocks["w3"]  = std::make_shared<Linear>(hidden, dim);
        }

        ggml_tensor* forward(GGMLRunnerContext* ctx, ggml_tensor* x) {
            auto g     = ctx->ggml_ctx;
            auto ab    = std::dynamic_pointer_cast<Linear>(blocks["w12"])->forward(ctx, x);  // [2h, n, 1]
            auto view  = [&](int i) { return ggml_cont(g, ggml_view_3d(g, ab, hidden, ab->ne[1], ab->ne[2], ab->nb[1], ab->nb[2], static_cast<size_t>(i) * hidden * ab->nb[0])); };
            auto gated = ggml_mul(g, ggml_silu(g, view(0)), view(1));
            return std::dynamic_pointer_cast<Linear>(blocks["w3"])->forward(ctx, gated);
        }
    };

    struct DiTBlock : public GGMLBlock {
        int64_t dim;

        void init_params(ggml_context* ctx, const String2TensorStorage&, const std::string = "") override {
            params["cross_gate"] = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
        }

        DiTBlock(int64_t dim, int64_t heads, int64_t hidden, int64_t cond_dim)
            : dim(dim) {
            blocks["ada"]        = std::make_shared<Linear>(cond_dim, 6 * dim);
            blocks["norm_in"]    = std::make_shared<RMSNorm>(dim, RMS_NORM_EPS, false);
            blocks["norm_mlp"]   = std::make_shared<RMSNorm>(dim, RMS_NORM_EPS, false);
            blocks["cross_norm"] = std::make_shared<RMSNorm>(dim, RMS_NORM_EPS);
            blocks["self_attn"]  = std::make_shared<SelfAttention>(dim, heads);
            blocks["cross_attn"] = std::make_shared<CrossAttention>(dim, heads);
            blocks["mlp"]        = std::make_shared<SwiGLU>(dim, hidden);
        }

        ggml_tensor* forward(GGMLRunnerContext* ctx, ggml_tensor* x, ggml_tensor* cond, const RopeInputs& rope, ggml_tensor* context) {
            auto g    = ctx->ggml_ctx;
            auto mod  = std::dynamic_pointer_cast<Linear>(blocks["ada"])->forward(ctx, cond);  // [6d, 1, 1]
            auto part = [&](int i) { return chunk(ctx, mod, dim, i); };
            auto norm = [&](const char* name, ggml_tensor* in) { return std::dynamic_pointer_cast<RMSNorm>(blocks[name])->forward(ctx, in); };

            auto h = ggml_ext_modulate(ctx, norm("norm_in", x), part(0), part(1));
            h      = std::dynamic_pointer_cast<SelfAttention>(blocks["self_attn"])->forward(ctx, h, rope);
            x      = ggml_add(g, x, ggml_mul(g, h, part(2)));

            h = std::dynamic_pointer_cast<CrossAttention>(blocks["cross_attn"])->forward(ctx, norm("cross_norm", x), context);
            x = ggml_add(g, x, ggml_mul(g, h, params["cross_gate"]));

            h = ggml_ext_modulate(ctx, norm("norm_mlp", x), part(3), part(4));
            h = std::dynamic_pointer_cast<SwiGLU>(blocks["mlp"])->forward(ctx, h);
            return ggml_add(g, x, ggml_mul(g, h, part(5)));
        }
    };

    struct SolsticeInputs {
        ggml_tensor* x       = nullptr;  // [32, 32, C, 1] noisy sprite
        ggml_tensor* sc      = nullptr;  // [32, 32, C, 1] previous x0 estimate (self-conditioning models)
        ggml_tensor* tokens  = nullptr;  // [text_dim, M, 1] real prompt tokens only
        ggml_tensor* t_emb   = nullptr;  // [256, 1, 1]
        ggml_tensor* w_emb   = nullptr;  // [256, 1, 1] (guidance-distilled models)
        float velocity_scale = 1.f;      // 1 / max(t, VELOCITY_TIME_FLOOR)
        RopeInputs rope_outer, rope_core, rope_pix;
    };

    struct SolsticeModel : public GGMLBlock {
        SolsticeConfig cfg;

        void init_params(ggml_context* ctx, const String2TensorStorage&, const std::string = "") override {
            if (cfg.core_loops > 1)
                params["loop_emb.weight"] = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, cfg.cond_dim, cfg.core_loops);
            if (cfg.dec_loops > 1)
                params["dec_loop_emb.weight"] = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, cfg.cond_dim, cfg.dec_loops);
        }

        explicit SolsticeModel(const SolsticeConfig& cfg)
            : cfg(cfg) {
            blocks["time_mlp.0"] = std::make_shared<Linear>(TIME_EMBED_DIM, cfg.cond_dim);
            blocks["time_mlp.2"] = std::make_shared<Linear>(cfg.cond_dim, cfg.cond_dim);
            if (cfg.guidance_input) {
                blocks["w_mlp.0"] = std::make_shared<Linear>(TIME_EMBED_DIM, cfg.cond_dim);
                blocks["w_mlp.2"] = std::make_shared<Linear>(cfg.cond_dim, cfg.cond_dim);
            }
            if (cfg.pooled_text) {
                blocks["pool_mlp.0"] = std::make_shared<Linear>(cfg.text_dim, cfg.cond_dim);
                blocks["pool_mlp.2"] = std::make_shared<Linear>(cfg.cond_dim, cfg.cond_dim);
                blocks["pool_norm"]  = std::make_shared<RMSNorm>(cfg.text_dim, RMS_NORM_EPS);
            }
            blocks["text_norm"]       = std::make_shared<RMSNorm>(cfg.text_dim, RMS_NORM_EPS);
            blocks["text_proj_outer"] = std::make_shared<Linear>(cfg.text_dim, cfg.outer_dim);
            blocks["text_proj_inner"] = std::make_shared<Linear>(cfg.text_dim, cfg.core_dim);
            blocks["stem_conv"]       = std::make_shared<SolsticeConv2d>(cfg.in_channels, cfg.stem, 3, 1, 1);
            for (int i = 0; i < 2; ++i) {
                blocks["stem_blocks." + std::to_string(i)] = std::make_shared<ConvResBlock>(cfg.stem, cfg.cond_dim);
                blocks["out_blocks." + std::to_string(i)]  = std::make_shared<ConvResBlock>(cfg.stem, cfg.cond_dim);
            }
            blocks["down_32"] = std::make_shared<SolsticeConv2d>(cfg.stem, cfg.outer_dim, 2, 2, 0);
            blocks["down_16"] = std::make_shared<SolsticeConv2d>(cfg.outer_dim, cfg.core_dim, 2, 2, 0);
            blocks["up_16"]   = std::make_shared<SolsticeConv2d>(cfg.core_dim, cfg.outer_dim, 3, 1, 1);
            blocks["fuse_16"] = std::make_shared<SolsticeConv2d>(2 * cfg.outer_dim, cfg.outer_dim, 1);
            blocks["up_32"]   = std::make_shared<SolsticeConv2d>(cfg.outer_dim, cfg.stem, 3, 1, 1);
            blocks["fuse_32"] = std::make_shared<SolsticeConv2d>(2 * cfg.stem, cfg.stem, 1);
            for (int i = 0; i < cfg.outer_blocks; ++i) {
                blocks["outer_encoder." + std::to_string(i)] = std::make_shared<DiTBlock>(cfg.outer_dim, cfg.outer_heads, cfg.outer_hidden, cfg.cond_dim);
                blocks["outer_decoder." + std::to_string(i)] = std::make_shared<DiTBlock>(cfg.outer_dim, cfg.outer_heads, cfg.outer_hidden, cfg.cond_dim);
            }
            for (int i = 0; i < cfg.core_blocks; ++i)
                blocks["bottleneck." + std::to_string(i)] = std::make_shared<DiTBlock>(cfg.core_dim, cfg.core_heads, cfg.core_hidden, cfg.cond_dim);
            for (int i = 0; i < cfg.pix_blocks; ++i)
                blocks["pix_blocks." + std::to_string(i)] = std::make_shared<DiTBlock>(cfg.stem, cfg.pix_heads, cfg.pix_hidden, cfg.cond_dim);
            if (cfg.pix_blocks > 0)
                blocks["text_proj_pix"] = std::make_shared<Linear>(cfg.text_dim, cfg.stem);
            blocks["out_norm"] = std::make_shared<GroupNorm>(GROUP_NORM_GROUPS, cfg.stem, GROUP_NORM_EPS);
            blocks["out_conv"] = std::make_shared<SolsticeConv2d>(cfg.stem, cfg.channels, 3, 1, 1);
        }

        ggml_tensor* linear(GGMLRunnerContext* ctx, const std::string& name, ggml_tensor* x) {
            return std::dynamic_pointer_cast<Linear>(blocks[name])->forward(ctx, x);
        }

        ggml_tensor* conv(GGMLRunnerContext* ctx, const std::string& name, ggml_tensor* x) {
            return std::dynamic_pointer_cast<SolsticeConv2d>(blocks[name])->forward(ctx, x);
        }

        ggml_tensor* mlp(GGMLRunnerContext* ctx, const std::string& name, ggml_tensor* x) {
            return linear(ctx, name + ".2", ggml_silu(ctx->ggml_ctx, linear(ctx, name + ".0", x)));
        }

        ggml_tensor* dit(GGMLRunnerContext* ctx, const std::string& name, ggml_tensor* x, ggml_tensor* cond, const RopeInputs& rope, ggml_tensor* context) {
            return std::dynamic_pointer_cast<DiTBlock>(blocks[name])->forward(ctx, x, cond, rope, context);
        }

        ggml_tensor* loop_cond(GGMLRunnerContext* ctx, ggml_tensor* cond, const char* table, int loop) {
            auto it = params.find(table);
            if (it == params.end())
                return cond;
            auto row = ggml_view_3d(ctx->ggml_ctx, it->second, cfg.cond_dim, 1, 1, it->second->nb[1], it->second->nb[1], static_cast<size_t>(loop) * it->second->nb[1]);
            return ggml_add(ctx->ggml_ctx, cond, row);
        }

        // Returns the velocity [32, 32, C, 1].
        ggml_tensor* forward(GGMLRunnerContext* ctx, const SolsticeInputs& in) {
            auto g = ctx->ggml_ctx;

            auto cond = mlp(ctx, "time_mlp", in.t_emb);  // [cond_dim, 1, 1]
            if (cfg.guidance_input)
                cond = ggml_add(g, cond, mlp(ctx, "w_mlp", in.w_emb));
            if (cfg.pooled_text) {
                // Mean over the real prompt tokens (the reference's masked mean).
                auto pooled = ggml_sum_rows(g, ggml_cont(g, ggml_transpose(g, in.tokens)));  // [1, text_dim, 1]
                pooled      = ggml_scale(g, ggml_reshape_3d(g, pooled, cfg.text_dim, 1, 1), 1.f / static_cast<float>(in.tokens->ne[1]));
                pooled      = std::dynamic_pointer_cast<RMSNorm>(blocks["pool_norm"])->forward(ctx, pooled);
                cond        = ggml_add(g, cond, mlp(ctx, "pool_mlp", pooled));
            }
            auto tok     = std::dynamic_pointer_cast<RMSNorm>(blocks["text_norm"])->forward(ctx, in.tokens);
            auto ctx_out = linear(ctx, "text_proj_outer", tok);
            auto ctx_in  = linear(ctx, "text_proj_inner", tok);

            auto h = in.sc ? ggml_concat(g, in.x, in.sc, 2) : in.x;
            h      = conv(ctx, "stem_conv", h);
            for (int i = 0; i < 2; ++i)
                h = std::dynamic_pointer_cast<ConvResBlock>(blocks["stem_blocks." + std::to_string(i)])->forward(ctx, h, cond);
            auto skip_32 = h;

            auto z = to_tokens(ctx, conv(ctx, "down_32", h));  // [outer_dim, 256, 1]
            for (int i = 0; i < cfg.outer_blocks; ++i)
                z = dit(ctx, "outer_encoder." + std::to_string(i), z, cond, in.rope_outer, ctx_out);
            auto skip_16 = to_image(ctx, z, OUTER_SIZE);

            z = to_tokens(ctx, conv(ctx, "down_16", skip_16));  // [core_dim, 64, 1]
            for (int loop = 0; loop < cfg.core_loops; ++loop) {
                auto cond_l = loop_cond(ctx, cond, "loop_emb.weight", loop);
                for (int i = 0; i < cfg.core_blocks; ++i)
                    z = dit(ctx, "bottleneck." + std::to_string(i), z, cond_l, in.rope_core, ctx_in);
            }

            h = conv(ctx, "up_16", ggml_upscale(g, to_image(ctx, z, CORE_SIZE), 2, GGML_SCALE_MODE_NEAREST));
            z = to_tokens(ctx, conv(ctx, "fuse_16", ggml_concat(g, h, skip_16, 2)));
            for (int loop = 0; loop < cfg.dec_loops; ++loop) {
                auto cond_d = loop_cond(ctx, cond, "dec_loop_emb.weight", loop);
                for (int i = 0; i < cfg.outer_blocks; ++i)
                    z = dit(ctx, "outer_decoder." + std::to_string(i), z, cond_d, in.rope_outer, ctx_out);
            }

            h = conv(ctx, "up_32", ggml_upscale(g, to_image(ctx, z, OUTER_SIZE), 2, GGML_SCALE_MODE_NEAREST));
            h = conv(ctx, "fuse_32", ggml_concat(g, h, skip_32, 2));
            if (cfg.pix_blocks > 0) {
                auto ctx_pix = linear(ctx, "text_proj_pix", tok);
                z            = to_tokens(ctx, h);
                for (int i = 0; i < cfg.pix_blocks; ++i)
                    z = dit(ctx, "pix_blocks." + std::to_string(i), z, cond, in.rope_pix, ctx_pix);
                h = to_image(ctx, z, IMAGE_SIZE);
            }
            for (int i = 0; i < 2; ++i)
                h = std::dynamic_pointer_cast<ConvResBlock>(blocks["out_blocks." + std::to_string(i)])->forward(ctx, h, cond);
            h       = ggml_silu(g, std::dynamic_pointer_cast<GroupNorm>(blocks["out_norm"])->forward(ctx, h));
            auto x0 = conv(ctx, "out_conv", h);
            return ggml_scale(g, ggml_sub(g, in.x, x0), in.velocity_scale);
        }
    };

    struct SolsticeRunner : public DiffusionModelRunner {
        SolsticeConfig config;
        SolsticeModel model;
        RopeTables rope_outer, rope_core, rope_pix;

        SolsticeRunner(ggml_backend_t backend,
                       const String2TensorStorage& tensor_storage_map      = {},
                       const std::string prefix                            = "",
                       std::shared_ptr<RunnerWeightManager> weight_manager = nullptr)
            : DiffusionModelRunner(backend, prefix, weight_manager),
              config(SolsticeConfig::detect_from_weights(tensor_storage_map, prefix)),
              model(config),
              rope_outer(make_rope_tables(OUTER_SIZE, OUTER_SIZE, config.outer_dim / config.outer_heads)),
              rope_core(make_rope_tables(CORE_SIZE, CORE_SIZE, config.core_dim / config.core_heads)),
              rope_pix(make_rope_tables(IMAGE_SIZE, IMAGE_SIZE, config.stem / config.pix_heads)) {
            model.init(params_ctx, tensor_storage_map, prefix);
        }

        std::string get_desc() override { return "Solstice"; }

        void get_param_tensors(std::map<std::string, ggml_tensor*>& tensors, const std::string& prefix) override {
            model.get_param_tensors(tensors, prefix);
        }

        sd::Tensor<float> compute(int n_threads, const DiffusionParams& diffusion_params) override {
            GGML_ASSERT(diffusion_params.x != nullptr);
            GGML_ASSERT(diffusion_params.timesteps != nullptr);
            const auto* extra = diffusion_extra_as<SolsticeDiffusionExtra>(diffusion_params);
            const auto& x     = *diffusion_params.x;
            if (x.dim() != 4 || x.shape()[0] != IMAGE_SIZE || x.shape()[1] != IMAGE_SIZE ||
                x.shape()[2] != config.channels || x.shape()[3] != 1) {
                throw sd::dgl::Error(SD_STATUS_INVALID_ARGUMENT, "Solstice draws one 32x32 RGBA sprite per call");
            }
            if (diffusion_params.context == nullptr || diffusion_params.context->empty() ||
                diffusion_params.context->shape()[0] != config.text_dim) {
                throw sd::dgl::Error(SD_STATUS_INVALID_ARGUMENT, "Solstice needs T5Gemma prompt embeddings in c_crossattn");
            }
            sd::Tensor<float> tokens = *diffusion_params.context;
            if (tokens.dim() == 2)
                tokens = sd::Tensor<float>({tokens.shape()[0], tokens.shape()[1], 1}, tokens.values());

            const float t = (*diffusion_params.timesteps)[0] / SCHEDULE_TIME_SCALE;
            auto t_emb    = make_time_embedding(t);
            auto w_emb    = make_time_embedding(extra->guidance);

            sd::Tensor<float> sc;
            if (config.self_conditioning()) {
                if (extra->self_condition != nullptr && extra->self_condition->shape() == x.shape()) {
                    sc = *extra->self_condition;
                    for (int64_t i = 0; i < sc.numel(); ++i)
                        sc.data()[i] = std::clamp(sc.data()[i], -1.f, 1.f);
                } else {
                    sc = sd::Tensor<float>::zeros(x.shape());
                }
            } else if (config.in_channels != config.channels) {
                sc = sd::Tensor<float>::zeros(x.shape());
            }

            sd::Tensor<float> v;
            ggml_tensor* graph_out = nullptr;
            auto get_graph         = [&]() -> ggml_cgraph* {
                ggml_cgraph* gf = new_graph_custom(SOLSTICE_GRAPH_SIZE);
                auto runner_ctx = get_context(gf);
                auto rope_in    = [&](const RopeTables& r) {
                    return RopeInputs{make_input(r.cos_row), make_input(r.sin_row), make_input(r.cos_col), make_input(r.sin_col)};
                };
                SolsticeInputs in;
                in.x              = make_input(x);
                in.sc             = sc.empty() ? nullptr : make_input(sc);
                in.tokens         = make_input(tokens);
                in.t_emb          = make_input(t_emb);
                in.w_emb          = config.guidance_input ? make_input(w_emb) : nullptr;
                in.velocity_scale = 1.f / std::max(t, VELOCITY_TIME_FLOOR);
                in.rope_outer     = rope_in(rope_outer);
                in.rope_core      = rope_in(rope_core);
                in.rope_pix       = rope_in(rope_pix);
                graph_out         = model.forward(&runner_ctx, in);
                ggml_set_output(graph_out);
                ggml_build_forward_expand(gf, graph_out);
                return gf;
            };
            auto read_outputs = [&]() {
                v = restore_trailing_singleton_dims(sd::make_sd_tensor_from_ggml<float>(graph_out), 4);
                return !v.empty();
            };
            if (!GGMLRunner::compute(get_graph, n_threads, true, true, read_outputs).has_value()) {
                if (!device_memory_error().empty())
                    throw sd::dgl::Error(SD_STATUS_OUT_OF_MEMORY, device_memory_error());
                throw std::runtime_error("Solstice forward pass failed");
            }
            return v;
        }
    };

}  // namespace Solstice

#endif  // __SD_MODEL_DIFFUSION_SOLSTICE_HPP__
