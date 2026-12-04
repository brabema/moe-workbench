#include "chat.h"
#include "common.h"
#include "ggml-backend.h"
#include "llama.h"
#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <sys/resource.h>
#include <vector>

namespace {

using json = nlohmann::json;
constexpr std::size_t max_request_bytes = 4 * 1024 * 1024;

void emit(const json & event) {
    std::cout << event.dump(-1, ' ', false, json::error_handler_t::replace) << '\n' << std::flush;
}

json read_request() {
    std::string input;
    std::array<char, 8192> buffer{};
    while (std::cin) {
        std::cin.read(buffer.data(), buffer.size());
        const auto count = static_cast<std::size_t>(std::cin.gcount());
        if (input.size() + count > max_request_bytes) {
            throw std::invalid_argument("The chat request exceeds 4 MiB.");
        }
        input.append(buffer.data(), count);
    }
    auto request = json::parse(input, nullptr, false);
    if (!request.is_object()) {
        throw std::invalid_argument("Expected one JSON chat request on standard input.");
    }
    return request;
}

int integer_option(const json & request, const char * key, int fallback, int low, int high) {
    const auto value = request.find(key);
    if (value == request.end()) {
        return fallback;
    }
    if (!value->is_number_integer() || *value < low || *value > high) {
        throw std::invalid_argument(std::string(key) + " must be an integer between " + std::to_string(low) +
                                    " and " + std::to_string(high) + ".");
    }
    return value->get<int>();
}

float number_option(const json & request, const char * key, float fallback, float low, float high) {
    const auto value = request.find(key);
    if (value == request.end()) {
        return fallback;
    }
    if (!value->is_number()) {
        throw std::invalid_argument(std::string(key) + " must be a number.");
    }
    const auto number = value->get<double>();
    if (!std::isfinite(number) || number < low || number > high) {
        throw std::invalid_argument(std::string(key) + " is outside its supported range.");
    }
    return static_cast<float>(number);
}

common_chat_templates_inputs chat_input(const json & request) {
    const auto messages = request.find("messages");
    if (messages == request.end() || !messages->is_array() || messages->empty()) {
        throw std::invalid_argument("Give at least one chat message.");
    }
    common_chat_templates_inputs input;
    input.enable_thinking = request.value("reasoning", false);
    for (const auto & message : *messages) {
        if (!message.is_object() || !message.contains("role") || !message.contains("content") ||
            !message.at("role").is_string() || !message.at("content").is_string()) {
            throw std::invalid_argument("Each chat message requires a role and text content.");
        }
        common_chat_msg item;
        item.role = message.at("role").get<std::string>();
        item.content = message.at("content").get<std::string>();
        if (item.role != "user" && item.role != "assistant" && (item.role != "system" || !input.messages.empty())) {
            throw std::invalid_argument("Use user and assistant messages with an optional initial system message.");
        }
        input.messages.push_back(std::move(item));
    }
    if (input.messages.back().role != "user") {
        throw std::invalid_argument("The conversation must end with a user message.");
    }
    return input;
}

using Counts = std::map<int32_t, uint64_t>;

json counts_json(const Counts & counts) {
    json value = json::object();
    for (const auto & [expert, count] : counts) {
        value[std::to_string(expert)] = count;
    }
    return value;
}

struct LayerTrace {
    Counts experts;
    Counts generated_experts;
};

struct Trace {
    std::map<int, LayerTrace> layers;
    bool prompt = true;
    bool failed = false;
};

// Read the router's output before the expert matrix multiply consumes these indices.
bool capture(ggml_tensor * tensor, bool ask, void * context) noexcept {
    constexpr std::string_view prefix = "ffn_moe_topk-";
    const std::string_view name = ggml_get_name(tensor);
    if (name.substr(0, prefix.size()) != prefix) {
        return !ask;
    }
    if (ask) {
        return true;
    }
    auto & trace = *static_cast<Trace *>(context);
    try {
        int layer = -1;
        const char * end = name.data() + name.size();
        const auto parsed = std::from_chars(name.data() + prefix.size(), end, layer);
        const std::size_t size = ggml_nbytes(tensor);
        if (parsed.ec != std::errc{} || parsed.ptr != end || layer < 0 || tensor->type != GGML_TYPE_I32 ||
            size < sizeof(int32_t) || size > 16 * 1024 * 1024) {
            trace.failed = true;
            return false;
        }
        std::vector<uint8_t> data(size);
        ggml_backend_tensor_get(tensor, data.data(), 0, size);
        auto & layer_trace = trace.layers[layer];
        auto & counts = trace.prompt ? layer_trace.experts : layer_trace.generated_experts;
        for (int64_t i3 = 0; i3 < tensor->ne[3]; ++i3) {
            for (int64_t i2 = 0; i2 < tensor->ne[2]; ++i2) {
                for (int64_t i1 = 0; i1 < tensor->ne[1]; ++i1) {
                    for (int64_t i0 = 0; i0 < tensor->ne[0]; ++i0) {
                        const std::size_t off = i3 * tensor->nb[3] + i2 * tensor->nb[2] +
                                                i1 * tensor->nb[1] + i0 * tensor->nb[0];
                        int32_t expert = -1;
                        if (off > size - sizeof(expert)) {
                            trace.failed = true;
                            return false;
                        }
                        std::memcpy(&expert, data.data() + off, sizeof(expert));
                        if (expert >= 0) {
                            ++counts[expert];
                        }
                    }
                }
            }
        }
        if (trace.prompt) {
            emit({{"event", "route"}, {"layer", layer}, {"experts", counts_json(counts)}});
        }
        return true;
    } catch (...) {
        trace.failed = true;
        return false;
    }
}

json layer_json(const Trace & trace) {
    json layers = json::object();
    for (const auto & [layer, counts] : trace.layers) {
        layers[std::to_string(layer)] = {
            {"experts", counts_json(counts.experts)},
            {"generated_experts", counts_json(counts.generated_experts)},
        };
    }
    return layers;
}

std::vector<llama_token> chat_tokens(const llama_model * model, const common_chat_templates_inputs & input) {
    if (llama_model_chat_template(model, nullptr) == nullptr) {
        throw std::runtime_error("The GGUF does not supply a chat template.");
    }
    const auto templates = common_chat_templates_init(model, "");
    const auto rendered = common_chat_templates_apply(templates.get(), input);
    const auto * vocab = llama_model_get_vocab(model);
    std::vector<llama_token> tokens;
    // Keep template control tokens distinct from text entered by the user.
    for (const auto & part : rendered.prompt.parts) {
        const auto part_tokens = common_tokenize(vocab, part.text, tokens.empty(), !part.is_input);
        tokens.insert(tokens.end(), part_tokens.begin(), part_tokens.end());
    }
    return tokens;
}

void process_batch(llama_context * context, llama_batch_ext * batch, const llama_token * tokens,
                   int count, llama_pos start, bool want_logits, const Trace & trace) {
    llama_batch_ext_clear(batch);
    for (int i = 0; i < count; ++i) {
        const int index = llama_batch_ext_add_token(batch, 0, tokens[i]);
        const llama_pos position = start + i;
        if (index < 0 || !llama_batch_ext_set_pos(batch, index, &position) ||
            !llama_batch_ext_set_output_logits(batch, index, want_logits && i == count - 1)) {
            throw std::runtime_error("Could not construct a model batch.");
        }
    }
    const int status = llama_process(context, LLAMA_PROCESS_TYPE_DECODE, batch);
    if (trace.failed) {
        throw std::runtime_error("The runtime could not read the selected expert indices.");
    }
    if (status != 0) {
        throw std::runtime_error("Model inference failed (code " + std::to_string(status) + ").");
    }
}

void emit_text(std::string & pending, bool final) {
    if (pending.empty()) {
        return;
    }
    std::size_t end = pending.size();
    if (!final) {
        // A token piece may end inside a UTF-8 character. Hold those bytes for the next piece.
        std::size_t lead = end - 1;
        while (lead > 0 && (static_cast<unsigned char>(pending[lead]) & 0xC0) == 0x80 && end - lead < 4) {
            --lead;
        }
        const auto byte = static_cast<unsigned char>(pending[lead]);
        const std::size_t width = byte >= 0xF0 && byte <= 0xF4 ? 4 :
                                  byte >= 0xE0 && byte <= 0xEF ? 3 :
                                  byte >= 0xC2 && byte <= 0xDF ? 2 : 1;
        if (end - lead < width) {
            end = lead;
        }
    }
    if (end > 0) {
        emit({{"event", "delta"}, {"text", pending.substr(0, end)}});
        pending.erase(0, end);
    }
}

void stream(const char * path, const json & request) {
    const int context_size = integer_option(request, "n_ctx", 512, 64, 8192);
    const int threads = integer_option(request, "threads", 2, 1, 128);
    const int max_tokens = integer_option(request, "max_tokens", 8, 1, 8192);
    const float temperature = number_option(request, "temperature", 0.0f, 0.0f, 2.0f);
    const float top_p = number_option(request, "top_p", 0.95f, 0.0f, 1.0f);
    const auto input = chat_input(request);

    auto model_params = llama_model_default_params();
    model_params.load_mode = LLAMA_LOAD_MODE_MMAP;
    model_params.n_gpu_layers = 0;
    model_params.use_extra_bufts = false;
    model_params.check_tensors = false;
    model_params.load_mtp = false;
    using Model = std::unique_ptr<llama_model, decltype(&llama_model_free)>;
    const Model model(llama_model_load_from_file(path, model_params), llama_model_free);
    if (!model) {
        throw std::runtime_error("The CPU runtime could not load the mapped GGUF model.");
    }
    auto tokens = chat_tokens(model.get(), input);
    if (tokens.empty() || tokens.size() >= static_cast<std::size_t>(context_size)) {
        throw std::invalid_argument("The tokenized chat must fit within the requested context.");
    }
    const int prompt_tokens = static_cast<int>(tokens.size());
    const int generation_limit = std::min(max_tokens, context_size - prompt_tokens);
    const int batch_size = std::min(32, context_size);
    Trace trace;
    auto context_params = llama_context_default_params();
    context_params.n_ctx = context_size;
    context_params.n_batch = batch_size;
    context_params.n_ubatch = batch_size;
    context_params.n_seq_max = 1;
    context_params.n_threads = threads;
    context_params.n_threads_batch = threads;
    context_params.offload_kqv = false;
    context_params.op_offload = false;
    context_params.cb_eval = capture;
    context_params.cb_eval_user_data = &trace;
    using Context = std::unique_ptr<llama_context, decltype(&llama_free)>;
    const Context context(llama_init_from_model(model.get(), context_params), llama_free);
    if (!context) {
        throw std::runtime_error("The CPU runtime could not create the model context.");
    }
    using Batch = std::unique_ptr<llama_batch_ext, decltype(&llama_batch_ext_free)>;
    const Batch batch(llama_batch_ext_init(context.get()), llama_batch_ext_free);
    if (!batch) {
        throw std::runtime_error("Could not allocate a model batch.");
    }
    using Sampler = std::unique_ptr<llama_sampler, decltype(&llama_sampler_free)>;
    const Sampler sampler(llama_sampler_chain_init(llama_sampler_chain_default_params()), llama_sampler_free);
    if (!sampler) {
        throw std::runtime_error("Could not allocate a sampler.");
    }
    if (temperature == 0.0f) {
        llama_sampler_chain_add(sampler.get(), llama_sampler_init_greedy());
    } else {
        llama_sampler_chain_add(sampler.get(), llama_sampler_init_top_p(top_p, 1));
        llama_sampler_chain_add(sampler.get(), llama_sampler_init_temp(temperature));
        llama_sampler_chain_add(sampler.get(), llama_sampler_init_dist(LLAMA_DEFAULT_SEED));
    }

    emit({{"event", "status"}, {"message", "Processing " + std::to_string(prompt_tokens) + " prompt tokens"}});
    for (int start = 0; start < prompt_tokens; start += batch_size) {
        const int count = std::min(batch_size, prompt_tokens - start);
        process_batch(context.get(), batch.get(), tokens.data() + start, count, start,
                      start + count == prompt_tokens, trace);
    }
    trace.prompt = false;
    const auto * vocab = llama_model_get_vocab(model.get());
    std::string pending_text;
    int completion_tokens = 0;
    int routed_completion_tokens = 0;
    std::string finish = "length";
    while (completion_tokens < generation_limit) {
        const auto token = llama_sampler_sample(sampler.get(), context.get(), -1);
        if (llama_vocab_is_eog(vocab, token)) {
            finish = "stop";
            break;
        }
        pending_text += common_token_to_piece(vocab, token, false);
        emit_text(pending_text, false);
        ++completion_tokens;
        if (completion_tokens < generation_limit) {
            process_batch(context.get(), batch.get(), &token, 1, prompt_tokens + completion_tokens - 1, true, trace);
            ++routed_completion_tokens;
        }
    }
    emit_text(pending_text, true);
    emit({{"event", "done"}, {"prompt_tokens", prompt_tokens}, {"completion_tokens", completion_tokens},
          {"routed_completion_tokens", routed_completion_tokens}, {"finish", finish}, {"layers", layer_json(trace)}});
}

} // namespace

int main(int argc, char ** argv) {
    // A failed demand read can raise SIGBUS while huge sparse model ranges are mapped.
    const rlimit core_limit{0, 0};
    if (setrlimit(RLIMIT_CORE, &core_limit) != 0) {
        emit({{"event", "error"}, {"error", "Could not disable native core dumps."}});
        return 1;
    }
    if (argc != 2) {
        emit({{"event", "error"}, {"error", "Usage: moeatlas-stream-chat <mapped first GGUF shard>"}});
        return 2;
    }
    try {
        const auto request = read_request();
        llama_backend_init();
        stream(argv[1], request);
        llama_backend_free();
        return 0;
    } catch (const std::exception & e) {
        emit({{"event", "error"}, {"error", e.what()}});
        return 1;
    }
}
