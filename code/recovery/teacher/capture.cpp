// Teacher-forced logits and final hidden activations from llama.cpp b12359.
#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;

struct Options {
    bool student;
    std::string model;
    fs::path tokens;
    fs::path output;
    std::string backends;
    int batch = 64;
    int top_k = 64;
    int stride = 1;
    float temperature = 2.0f;
    std::string tensor_split = "19,23";
    std::string adapter{};
};

static Options options(int argc, char ** argv) {
    if (argc < 6 || (argc - 6) % 2 != 0) {
        throw std::runtime_error("Usage: capture <teacher|student> MODEL TOKENS OUTPUT BACKEND_DIR "
            "[--batch N] [--top-k N] [--stride N] [--temperature T] [--tensor-split X,Y] [--adapter GGUF]");
    }
    const std::string kind = argv[1];
    if (kind != "teacher" && kind != "student") {
        throw std::runtime_error("Expected teacher or student");
    }
    Options args{kind == "student", argv[2], argv[3], argv[4], argv[5]};
    for (int i = 6; i < argc; i += 2) {
        const std::string option = argv[i];
        const std::string value = argv[i + 1];
        if (option == "--batch") {
            args.batch = std::stoi(value);
        } else if (option == "--stride") {
            args.stride = std::stoi(value);
        } else if (option == "--top-k") {
            args.top_k = std::stoi(value);
        } else if (option == "--temperature") {
            args.temperature = std::stof(value);
        } else if (option == "--tensor-split") {
            args.tensor_split = value;
        } else if (option == "--adapter") {
            args.adapter = value;
        } else {
            throw std::runtime_error("Unknown option " + option);
        }
    }
    if (args.batch <= 0 || args.top_k <= 0 || args.stride <= 0 ||
        !std::isfinite(args.temperature) || args.temperature <= 0) {
        throw std::runtime_error("Batch, top-k, stride and temperature must be positive");
    }
    return args;
}

struct Sequence {
    int first_target;
    std::vector<llama_token> tokens;
};

struct HeadTap {
    int width;
    std::vector<float> rows{};
    std::vector<ggml_fp16_t> half{};
    const char * error = nullptr;
};

static bool read_head_activation(ggml_tensor * tensor, bool ask, void * user_data) {
    const bool selected = std::strcmp(tensor->name, "result_norm") == 0;
    if (ask) {
        return selected;
    }
    if (!selected) {
        return true;
    }
    auto & tap = *static_cast<HeadTap *>(user_data);
    if (tensor->ne[0] != tap.width || tensor->ne[1] <= 0 || tensor->ne[2] != 1 ||
        tensor->ne[3] != 1 || !ggml_is_contiguous(tensor) ||
        (tensor->type != GGML_TYPE_F32 && tensor->type != GGML_TYPE_F16)) {
        tap.error = "result_norm is not a contiguous F32/F16 vocabulary-projection input";
        return false;
    }
    const auto count = static_cast<size_t>(tensor->ne[0] * tensor->ne[1]);
    const auto first = tap.rows.size();
    tap.rows.resize(first + count);
    if (tensor->type == GGML_TYPE_F32) {
        ggml_backend_tensor_get(tensor, tap.rows.data() + first, 0, count * sizeof(float));
    } else {
        tap.half.resize(count);
        ggml_backend_tensor_get(tensor, tap.half.data(), 0, count * sizeof(ggml_fp16_t));
        ggml_fp16_to_fp32_row(tap.half.data(), tap.rows.data() + first, count);
    }
    return true;
}

static std::vector<Sequence> read_sequences(const fs::path & file) {
    std::ifstream stream(file);
    if (!stream) {
        throw std::runtime_error("Cannot open " + file.string());
    }
    std::vector<Sequence> sequences;
    std::string line;
    while (std::getline(stream, line)) {
        std::istringstream numbered(line);
        numbered >> std::ws;
        if (numbered.eof()) {
            continue;
        }
        Sequence row;
        if (!(numbered >> row.first_target)) {
            throw std::runtime_error("Expected first scored target position");
        }
        llama_token token;
        while (numbered >> token) {
            row.tokens.push_back(token);
        }
        if (!numbered.eof() || row.first_target < 1 ||
            static_cast<size_t>(row.first_target) >= row.tokens.size()) {
            throw std::runtime_error("Invalid explicit token sequence");
        }
        sequences.push_back(std::move(row));
    }
    if (sequences.empty()) {
        throw std::runtime_error("The token corpus contains no scored sequences");
    }
    return sequences;
}

static std::vector<float> split_values(const std::string & text) {
    if (text == "auto") {
        return {};
    }
    std::istringstream stream(text);
    std::string field;
    std::vector<float> values;
    const size_t devices = llama_max_devices();
    while (std::getline(stream, field, ',')) {
        const float value = std::stof(field);
        if (value < 0 || !std::isfinite(value) || values.size() == devices) {
            throw std::runtime_error("Invalid split vector");
        }
        values.push_back(value);
    }
    if (values.empty() || std::accumulate(values.begin(), values.end(), 0.0f) <= 0) {
        throw std::runtime_error("Tensor split has no positive allocation");
    }
    values.resize(devices, 0.0f);
    return values;
}

template<typename T>
static void write_binary(std::ofstream & stream, const T * data, size_t count) {
    stream.write(reinterpret_cast<const char *>(data), static_cast<std::streamsize>(count * sizeof(T)));
    if (!stream) {
        throw std::runtime_error("Unable to write capture file");
    }
}

static void write_teacher_row(const float * logits, std::vector<int32_t> & indices,
                              std::vector<float> & probabilities, float temperature,
                              std::ofstream & id_stream, std::ofstream & probability_stream) {
    auto top = probabilities.size() - 1;
    auto end = indices.begin() + top;
    std::iota(indices.begin(), indices.end(), 0);
    auto descending = [logits](auto x, auto y) {
        return logits[x] == logits[y] ? x < y : logits[x] > logits[y];
    };
    std::nth_element(indices.begin(), end, indices.end(), descending);
    std::sort(indices.begin(), end, descending);
    const float max_logit = logits[indices[0]];
    double sum = 0.0;
    for (size_t token = 0; token < indices.size(); ++token) {
        sum += std::exp((logits[token] - max_logit) / temperature);
    }
    if (!std::isfinite(sum) || sum < 1.0) {
        throw std::runtime_error("Teacher emitted nonfinite logits");
    }
    double mass = 0.0;
    for (size_t i = 0; i < top; ++i) {
        const double prob = std::exp((logits[indices[i]] - max_logit) / temperature) / sum;
        probabilities[i] = static_cast<float>(prob);
        mass += prob;
    }
    probabilities[top] = static_cast<float>(std::max(0.0, 1.0 - mass));
    write_binary(id_stream, indices.data(), top);
    write_binary(probability_stream, probabilities.data(), probabilities.size());
}

int main(int argc, char ** argv) {
    try {
        const auto args = options(argc, argv);
        const auto sequences = read_sequences(args.tokens);
        size_t max_length = 0;
        for (const auto & row : sequences) {
            max_length = std::max(max_length, row.tokens.size());
        }
        if (max_length > 32768) {
            throw std::runtime_error("A calibration sequence exceeds 32768 tokens");
        }
        if (!fs::create_directory(args.output)) {
            throw std::runtime_error("Choose a new output directory");
        }

        ggml_backend_load_all_from_path(args.backends.c_str());
        llama_backend_init();
        auto model_args = llama_model_default_params();
        auto split = split_values(args.tensor_split);
        model_args.n_gpu_layers = -1;
        model_args.split_mode = LLAMA_SPLIT_MODE_LAYER;
        model_args.load_mode = LLAMA_LOAD_MODE_MMAP;
        model_args.lazy_mode = LLAMA_LAZY_MODE_ON;
        model_args.tensor_split = split.empty() ? nullptr : split.data();
        llama_model * model = llama_model_load_from_file(args.model.c_str(), model_args);
        if (!model) {
            throw std::runtime_error("Unable to load " + args.model);
        }
        const int vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
        // qwen4exp's public n_embd_out is the wide MTP residual, not the vocabulary-head input.
        const int hidden = llama_model_n_embd(model);
        if (hidden <= 0 || args.top_k >= vocab) {
            throw std::runtime_error("Capture dimensions are invalid");
        }
        auto ctx_args = llama_context_default_params();
        ctx_args.n_ctx = std::max<size_t>(256, max_length);
        ctx_args.n_batch = args.batch;
        ctx_args.n_ubatch = args.batch;
        ctx_args.n_threads = 6;
        ctx_args.n_threads_batch = 6;
        HeadTap head{hidden};
        ctx_args.embeddings = false;
        if (args.student) {
            ctx_args.cb_eval = read_head_activation;
            ctx_args.cb_eval_user_data = &head;
        }
        ctx_args.pooling_type = LLAMA_POOLING_TYPE_NONE;
        ctx_args.attention_type = LLAMA_ATTENTION_TYPE_CAUSAL;
        ctx_args.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        ctx_args.type_k = GGML_TYPE_F16;
        ctx_args.type_v = GGML_TYPE_F16;
        llama_context * ctx = llama_init_from_model(model, ctx_args);
        if (!ctx) {
            throw std::runtime_error("Unable to initialize inference context");
        }
        if (!args.adapter.empty()) {
            llama_adapter_lora * adapter = llama_adapter_lora_init(model, args.adapter.c_str());
            float scale = 1.0f;
            if (!adapter || llama_set_adapters_lora(ctx, &adapter, 1, &scale) != 0) {
                throw std::runtime_error("Unable to attach LoRA adapter");
            }
        }

        std::ofstream coordinates(args.output / "rows.i32", std::ios::binary);
        std::ofstream first(args.output / (args.student ? "hidden.f16" : "teacher_ids.i32"), std::ios::binary);
        std::ofstream second(args.output / (args.student ? "logits.f16" : "teacher_prob.f32"), std::ios::binary);
        std::vector<int32_t> top_ids(args.student ? 0 : vocab);
        std::vector<float> probabilities(args.student ? 0 : args.top_k + 1);
        std::vector<ggml_fp16_t> half(args.student ? std::max(vocab, hidden) : 0);
        auto batch = llama_batch_init(args.batch, 0, 1);

        size_t row_count = 0;
        for (size_t s = 0; s < sequences.size(); ++s) {
            const Sequence & sequence = sequences[s];
            for (const auto token : sequence.tokens) {
                if (token < 0 || token >= vocab) {
                    throw std::runtime_error("Token ID out of vocabulary");
                }
            }
            llama_memory_clear(llama_get_memory(ctx), true);
            for (int pos = 0; pos < static_cast<int>(sequence.tokens.size()) - 1;) {
                const int count = std::min(args.batch, static_cast<int>(sequence.tokens.size()) - 1 - pos);
                batch.n_tokens = count;
                for (int i = 0; i < count; ++i) {
                    batch.token[i] = sequence.tokens[pos + i];
                    batch.pos[i] = pos + i;
                    batch.n_seq_id[i] = 1;
                    batch.seq_id[i][0] = 0;
                    // Preserve each batch row's position in the tapped vocabulary-head input.
                    batch.logits[i] = true;
                }
                head.rows.clear();
                head.error = nullptr;
                const int status = llama_decode(ctx, batch);
                if (head.error) {
                    throw std::runtime_error(head.error);
                }
                if (status != 0) {
                    throw std::runtime_error("llama_decode failed");
                }
                if (args.student && head.rows.size() != static_cast<size_t>(count) * hidden) {
                    throw std::runtime_error("result_norm did not yield one head activation per batch row");
                }
                for (int i = 0; i < count; ++i) {
                    const int target = pos + i + 1;
                    if (target < sequence.first_target || (target - sequence.first_target) % args.stride != 0) {
                        continue;
                    }
                    const int32_t location[] = {static_cast<int32_t>(s), target, sequence.tokens[target]};
                    const float * logits = llama_get_logits_ith(ctx, i);
                    if (!logits) {
                        throw std::runtime_error("The runtime did not expose requested raw logits");
                    }
                    write_binary(coordinates, location, 3);
                    if (args.student) {
                        const float * features = head.rows.data() + static_cast<size_t>(i) * hidden;
                        ggml_fp32_to_fp16_row(features, half.data(), hidden);
                        write_binary(first, half.data(), hidden);
                        ggml_fp32_to_fp16_row(logits, half.data(), vocab);
                        write_binary(second, half.data(), vocab);
                    } else {
                        write_teacher_row(logits, top_ids, probabilities, args.temperature, first, second);
                    }
                    ++row_count;
                }
                pos += count;
            }
            if ((s + 1) % 10 == 0 || s + 1 == sequences.size()) {
                std::cerr << "Captured " << row_count << " rows from " << s + 1 << "/" << sequences.size() << " sequences\n";
            }
        }
        coordinates.close();
        first.close();
        second.close();
        if (!coordinates || !first || !second || row_count == 0) {
            throw std::runtime_error("Incomplete capture");
        }
        std::ofstream shape(args.output / "shape.txt");
        shape << row_count << " " << vocab << " " << hidden << " " << args.top_k << " "
              << args.temperature << " " << args.student << "\n";
        shape.close();
        if (!shape) {
            throw std::runtime_error("Unable to write capture metadata");
        }
        llama_batch_free(batch);
        llama_free(ctx);
        llama_model_free(model);
        llama_backend_free();
        return 0;
    } catch (const std::exception & error) {
        std::cerr << "capture: " << error.what() << "\n";
        return 1;
    }
}
