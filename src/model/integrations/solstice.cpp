#include "model/diffusion/solstice.hpp"
#include "conditioning/llm_conditioner.h"
#include "model_build_context.h"
#include "model_definition.h"

static bool build_solstice(const sd::model_builders::Context& ctx, const TokenizerConfig& tokenizers, sd::model_builders::CoreRunners& result) {
    const auto& tensor_storage_map = ctx.tensor_storage_map;
    if (ctx.build_conditioner) {
        result.conditioner = sd::make_llm_conditioner(ctx.backends.runtime_backend(SDBackendModule::TE),
                                                      tensor_storage_map,
                                                      ctx.version,
                                                      false,
                                                      ctx.weight_manager,
                                                      tokenizers);
    }
    if (ctx.build_diffusion) {
        const std::string prefix = tensor_storage_map.count("model.diffusion_model.stem_conv.weight") ? "model.diffusion_model" : "";
        result.diffusion         = std::make_shared<Solstice::SolsticeRunner>(ctx.backends.runtime_backend(SDBackendModule::DIFFUSION),
                                                                              tensor_storage_map,
                                                                              prefix,
                                                                              ctx.weight_manager);
    }
    return true;
}

const std::vector<ModelDefinition>& solstice_definitions() {
    static const std::vector<ModelDefinition> definitions = [] {
        std::vector<ModelDefinition> result;
        {
            ModelDefinition definition;
            definition.version                        = VERSION_SOLSTICE;
            definition.geometry                       = {1, 4, 4};
            definition.name                           = "Solstice";
            definition.id                             = "solstice";
            definition.traits.is_dit                  = true;
            definition.traits.fake_vae                = true;
            definition.sampling                       = {SOLSTICE_FLOW_PRED, INFINITY};
            definition.sampling.default_sample_method = HEUN_SAMPLE_METHOD;
            definition.sampling.default_scheduler     = DISCRETE_SCHEDULER;
            definition.sampling.default_sample_steps  = 30;
            definition.sampling.default_txt_cfg       = 4.f;
            definition.build                          = build_solstice;
            result.push_back(std::move(definition));
        }
        {
            // Turbo and Guidance checkpoints: classifier-free guidance is distilled into a
            // guidance-scale input, so they sample with Euler and no separate CFG pass.
            ModelDefinition definition;
            definition.version                             = VERSION_SOLSTICE_DISTILLED;
            definition.geometry                            = {1, 4, 4};
            definition.name                                = "Solstice Turbo";
            definition.id                                  = "solstice_turbo";
            definition.traits.is_dit                       = true;
            definition.traits.fake_vae                     = true;
            definition.sampling                            = {SOLSTICE_FLOW_PRED, INFINITY};
            definition.sampling.default_sample_method      = EULER_SAMPLE_METHOD;
            definition.sampling.default_scheduler          = DISCRETE_SCHEDULER;
            definition.sampling.default_sample_steps       = 20;
            definition.sampling.default_txt_cfg            = 1.f;
            definition.sampling.default_distilled_guidance = 4.f;
            definition.build                               = build_solstice;
            result.push_back(std::move(definition));
        }
        return result;
    }();
    return definitions;
}
