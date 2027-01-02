// Standalone client of the b13876 C API. No Lattice crate links these libraries.
#include <ggml-backend.h>
#include <gguf.h>
#include <llama.h>

#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using Tokens = std::vector<llama_token>;
using Vector = std::array<float, 384>;
using Batch = std::vector<Vector>;

static void require(bool ok, const char *reason) {
    if (!ok) throw std::runtime_error(reason);
}

static void check_file(const char *file) {
    std::unique_ptr<gguf_context, decltype(&gguf_free)> data(
        gguf_init_from_file(file, {true, nullptr}), gguf_free);
    require(data && gguf_get_n_tensors(data.get()) > 0, "empty GGUF");
    for (int64_t i = 0; i < gguf_get_n_tensors(data.get()); ++i) {
        require(gguf_get_tensor_type(data.get(), i) == GGML_TYPE_F32, "expected F32 GGUF");
    }
}

static Tokens tokenize(const llama_vocab *vocab, const std::string &text) {
    const bool unigram = llama_vocab_type(vocab) == LLAMA_VOCAB_TYPE_UGM;
    Tokens result(512);
    const int n = llama_tokenize(vocab, text.data(), int32_t(text.size()), result.data(),
                                 int32_t(result.size()), !unigram, false);
    require(n > 0, "token mismatch");
    result.resize(n);
    if (unigram) {
        // UGM normally adds only EOS. This BERT model requires both marks.
        result.insert(result.begin(), llama_vocab_bos(vocab));
        result.push_back(llama_vocab_eos(vocab));
    }
    return result;
}

struct Block {
    std::unique_ptr<llama_batch_ext, decltype(&llama_batch_ext_free)> batch;
    size_t rows;
};
using Inputs = std::vector<Block>;

static Inputs prepare(llama_context *ctx, const std::vector<Tokens> &ids, size_t cap, size_t limit) {
    Inputs blocks;
    for (size_t start = 0; start < ids.size();) {
        Block block{{llama_batch_ext_init(ctx), llama_batch_ext_free}, 0};
        auto *batch = block.batch.get();
        require(batch, "missing batch");
        size_t end = start, total = 0;
        while (end < ids.size() && end - start < limit && end - start < llama_n_seq_max(ctx)
               && total + ids[end].size() <= cap) {
            llama_pos pos = 0;
            for (auto token : ids[end]) {
                const int i = llama_batch_ext_add_token(batch, llama_seq_id(end - start), token);
                require(i >= 0 && llama_batch_ext_set_pos(batch, i, &pos)
                            && llama_batch_ext_set_output_embd(batch, i, true), "invalid batch");
                ++pos;
            }
            total += ids[end++].size();
        }
        require(end > start, "sequence exceeds batch capacity");
        block.rows = end - start;
        blocks.push_back(std::move(block));
        start = end;
    }
    return blocks;
}

static Batch forward(llama_context *ctx, const Inputs &blocks, size_t n) {
    Batch result(n);
    size_t start = 0;
    for (const auto &block : blocks) {
        if (auto memory = llama_get_memory(ctx)) llama_memory_clear(memory, true);
        auto *batch = block.batch.get();
        const size_t end = start + block.rows;
        // This tag's embedding example uses DECODE. BERT has no KV memory and enters encode.
        require(llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) == 0, "embedding failed");
        for (size_t i = start; i < end; ++i) {
            const float *v = llama_get_embeddings_seq(ctx, llama_seq_id(i - start));
            require(v, "missing pooled row");
            double square = 0;
            for (size_t j = 0; j < result[i].size(); ++j) square += double(v[j]) * v[j];
            require(std::isfinite(square) && square > 0, "invalid pooled row");
            const double inv = 1.0 / std::sqrt(square);
            for (size_t j = 0; j < result[i].size(); ++j) result[i][j] = float(v[j] * inv);
        }
        start = end;
    }
    return result;
}

static void serve(const char *file, const std::string &prefix, int threads, uint32_t cap) {
    const auto opening = std::chrono::steady_clock::now();
    check_file(file);
    auto mp = llama_model_default_params();
    ggml_backend_dev_t devices[] = {nullptr};
    mp.devices = devices;
    mp.n_gpu_layers = 0;
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
        llama_model_load_from_file(file, mp), llama_model_free);
    auto *m = model.get();
    char arch[32] = {};
    require(m && llama_model_meta_val_str(m, "general.architecture", arch, sizeof(arch)) > 0
                && std::string(arch) == "bert" && llama_model_n_ctx_train(m) == 512
                && llama_model_n_embd_out(m) == 384 && llama_model_n_layer(m) == 12
                && llama_model_n_head(m) == 12, "expected E5-small BERT geometry");
    auto *vocab = llama_model_get_vocab(m);
    require(vocab && llama_vocab_n_tokens(vocab) == 250037, "unexpected vocabulary");
    auto cp = llama_context_default_params();
    cp.n_ctx = cp.n_batch = cp.n_ubatch = cap;
    cp.n_seq_max = 64;
    cp.n_threads = cp.n_threads_batch = threads;
    cp.embeddings = cp.kv_unified = true;
    cp.type_act = GGML_TYPE_F32;
    cp.op_offload = cp.offload_kqv = false;
    cp.attention_type = LLAMA_ATTENTION_TYPE_NON_CAUSAL;
    cp.pooling_type = LLAMA_POOLING_TYPE_MEAN;
    std::unique_ptr<llama_context, decltype(&llama_free)> ctx(llama_init_from_model(m, cp), llama_free);
    require(ctx && llama_pooling_type(ctx.get()) == LLAMA_POOLING_TYPE_MEAN
                && llama_n_ubatch(ctx.get()) >= cap, "unsupported embedding context");
    require(llama_n_threads_batch(ctx.get()) == threads && !llama_get_causal_attn(ctx.get()),
            "engine settings differ");
    const auto opened = std::chrono::steady_clock::now() - opening;
    std::cerr << "open_ns=" << std::chrono::duration_cast<std::chrono::nanoseconds>(opened).count() << '\n';
    std::cerr << "library " << llama_version() << '\n';
    std::cerr << "settings {\"version\":\"b13876\",\"threads\":" << llama_n_threads_batch(ctx.get())
              << ",\"token_cap\":" << cap << ",\"gpu_layers\":0}\n";
    std::cout << std::setprecision(9);
    std::string line;
    while (std::getline(std::cin, line)) {
        std::istringstream header(line);
        std::string mode;
        int n, warm, kept;
        require(bool(header >> mode >> n >> warm >> kept) && n > 0 && n <= 1000, "bad job");
        const auto pos = mode.find('-');
        const auto pack = pos == std::string::npos ? "" : mode.substr(pos);
        mode = mode.substr(0, pos);
        require((mode == "ids" || mode == "text")
                    && (pack.empty() || pack == "-serial" || pack == "-four"), "bad mode");
        const size_t limit = pack == "-serial" ? 1 : pack == "-four" ? 4 : llama_n_seq_max(ctx.get());
        std::vector<std::string> raw(n);
        std::vector<Tokens> ids(n);
        for (int i = 0; i < n; ++i) {
            require(bool(std::getline(std::cin, line)), "missing input");
            std::istringstream row(line);
            std::getline(row, raw[i], '\t');
            llama_token token;
            while (row >> token) ids[i].push_back(token);
            require(tokenize(vocab, prefix + raw[i]) == ids[i], "token mismatch");
        }
        const auto inputs = mode == "ids" ? prepare(ctx.get(), ids, cap, limit) : Inputs{};
        auto invoke = [&]() {
            if (mode == "ids") return forward(ctx.get(), inputs, ids.size());
            std::vector<Tokens> parsed;
            parsed.reserve(raw.size());
            for (const auto &s : raw) parsed.push_back(tokenize(vocab, prefix + s));
            return forward(ctx.get(), prepare(ctx.get(), parsed, cap, limit), parsed.size());
        };
        auto vectors = invoke();
        for (int i = 0; i < warm; ++i) invoke();
        using Clock = std::chrono::steady_clock;
        std::vector<int64_t> durations;
        for (int i = 0; i < kept; ++i) {
            auto start = Clock::now();
            auto next = invoke();
            auto elapsed = Clock::now() - start;
            durations.push_back(std::chrono::duration_cast<std::chrono::nanoseconds>(elapsed).count());
            vectors.swap(next);
        }
        for (auto ns : durations) std::cout << ns << ' ';
        std::cout << '\n';
        for (const auto &row : vectors) {
            for (float f : row) std::cout << f << ' ';
            std::cout << '\n';
        }
    }
}

int main(int argc, char **argv) {
    if (!std::getenv("LATTICE_BENCH_LOCK_STATUS") || argc != 6) return 2;
    if (!ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU))
        ggml_backend_load_all_from_path(argv[5]);
    if (!ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU)) return 77;
    llama_backend_init();
    int rc = 0;
    try {
        serve(argv[1], std::string(argv[2]) + ": ", std::stoi(argv[3]), std::stoul(argv[4]));
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        rc = 1;
    }
    llama_backend_free();
    return rc;
}
