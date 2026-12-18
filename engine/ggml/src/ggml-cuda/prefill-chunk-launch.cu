#include "prefill-chunk-launch.cuh"

#include "common.cuh"

#include <cuda.h>

#include <cstdlib>
#include <cstring>
#include <map>
#include <tuple>
#include <utility>
#include <vector>

// The chunk loop of a square F32 product issues one cublasSgemm per chunk_n columns. Every chunk runs the same kernel
// with the same parameters, apart from the chunk's pointers and nothing else, so on the first use of a shape this file
// captures one chunk call (and one call twice as wide, to find the column count and its grid dimension), and from then
// on launches that kernel once over all the full chunks: the column count is n_full * chunk_n, the grid's column
// dimension is n_full times its size, and the A, B and C pointers are the call's. A tile of the output depends only on
// its own columns (no split-K across them), so the bytes are the loop's. The kernel is reached through the driver's
// entry points, found by the runtime, so no library is linked that the runtime does not already link.
// GGML_CUDA_PREFILL_ROT_LAUNCH=0 turns the path off (for A/B runs only).

namespace {

using pfn_launch_kernel = CUresult (*)(CUfunction, unsigned int, unsigned int, unsigned int, unsigned int,
                                       unsigned int, unsigned int, unsigned int, CUstream, void **, void **);
using pfn_param_info    = CUresult (*)(CUfunction, size_t, size_t *, size_t *);
using pfn_node_params   = CUresult (*)(CUgraphNode, CUDA_KERNEL_NODE_PARAMS *);

struct driver_entry {
    pfn_launch_kernel launch     = nullptr;
    pfn_param_info    param_info = nullptr;
    pfn_node_params   node_params = nullptr;

    bool ok() const { return launch != nullptr && param_info != nullptr && node_params != nullptr; }
};

const driver_entry & driver() {
    static const driver_entry d = [] {
        driver_entry e;
        const char * names[3] = { "cuLaunchKernel", "cuFuncGetParamInfo", "cuGraphKernelNodeGetParams" };
        void * fn[3] = { nullptr, nullptr, nullptr };
        for (int i = 0; i < 3; ++i) {
            cudaDriverEntryPointQueryResult q = cudaDriverEntryPointSymbolNotFound;
#if CUDART_VERSION >= 12050
            const cudaError_t err = cudaGetDriverEntryPointByVersion(names[i], &fn[i], CUDART_VERSION, cudaEnableDefault, &q);
#else
            const cudaError_t err = cudaGetDriverEntryPoint(names[i], &fn[i], cudaEnableDefault, &q);
#endif
            if (err != cudaSuccess || q != cudaDriverEntryPointSuccess || fn[i] == nullptr) {
                (void) cudaGetLastError();
                return e;
            }
        }
        e.launch      = (pfn_launch_kernel) fn[0];
        e.param_info  = (pfn_param_info)    fn[1];
        e.node_params = (pfn_node_params)   fn[2];
        return e;
    }();
    return d;
}

// One captured chunk call: the kernel cuBLAS runs for it, with the parameter bytes it was launched with.
struct chunk_kernel {
    bool ok = false;
    CUfunction func = nullptr;
    unsigned int grid[3]  = {};
    unsigned int block[3] = {};
    unsigned int shmem = 0;
    std::vector<std::vector<unsigned char>> args; // one entry per kernel parameter
    std::vector<size_t> a_args; // parameters holding the A pointer
    std::vector<size_t> b_args; // parameters holding the B pointer
    std::vector<size_t> c_args; // parameters holding the C pointer
    size_t n_arg = 0;           // parameter holding the column count
    int n_grid = 0;             // grid dimension that scales with the column count
};

// M, K, lda, ldb, ldc, the bits of alpha and of beta
using chunk_key = std::tuple<int64_t, int64_t, int64_t, int64_t, int64_t, uint32_t, uint32_t>;

std::map<chunk_key, chunk_kernel> & chunk_cache() {
    static std::map<chunk_key, chunk_kernel> cache;
    return cache;
}

uint32_t float_bits(float f) {
    uint32_t u;
    memcpy(&u, &f, sizeof(u));
    return u;
}

int64_t read_int(const std::vector<unsigned char> & b) {
    if (b.size() == 4) {
        int32_t v;
        memcpy(&v, b.data(), 4);
        return v;
    }
    int64_t v;
    memcpy(&v, b.data(), 8);
    return v;
}

void write_int(std::vector<unsigned char> & b, int64_t v) {
    if (b.size() == 4) {
        const int32_t w = (int32_t) v;
        memcpy(b.data(), &w, 4);
    } else {
        memcpy(b.data(), &v, 8);
    }
}

void write_ptr(std::vector<unsigned char> & b, const void * p) {
    const uint64_t v = (uint64_t)(uintptr_t) p;
    memcpy(b.data(), &v, 8);
}

// Captures one chunk-shaped cublasSgemm (cols columns) on stream and reads the kernel node it makes. A capture only
// records the call: nothing runs and nothing is written.
bool capture_chunk(cudaStream_t stream, cublasHandle_t handle, int64_t M, int64_t cols, int64_t K, const float * alpha,
                   const float * A, int64_t lda, const float * B, int64_t ldb, const float * beta, float * C, int64_t ldc,
                   chunk_kernel & out) {
    if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    const cublasStatus_t st = cublasSgemm(handle, CUBLAS_OP_T, CUBLAS_OP_N, M, cols, K, alpha, A, lda, B, ldb, beta, C, ldc);
    cudaGraph_t graph = nullptr;
    const cudaError_t end = cudaStreamEndCapture(stream, &graph);
    bool ok = st == CUBLAS_STATUS_SUCCESS && end == cudaSuccess && graph != nullptr;

    size_t n_nodes = 0;
    cudaGraphNode_t node = nullptr;
    ok = ok && cudaGraphGetNodes(graph, nullptr, &n_nodes) == cudaSuccess && n_nodes == 1;
    ok = ok && cudaGraphGetNodes(graph, &node, &n_nodes) == cudaSuccess;
    cudaGraphNodeType type = cudaGraphNodeTypeEmpty;
    ok = ok && cudaGraphNodeGetType(node, &type) == cudaSuccess && type == cudaGraphNodeTypeKernel;

    CUDA_KERNEL_NODE_PARAMS kp = {};
    ok = ok && driver().node_params(reinterpret_cast<CUgraphNode>(node), &kp) == CUDA_SUCCESS;
    ok = ok && kp.func != nullptr && kp.extra == nullptr && kp.kernelParams != nullptr;

    if (ok) {
        out = chunk_kernel();
        out.func = kp.func;
        out.grid[0] = kp.gridDimX;
        out.grid[1] = kp.gridDimY;
        out.grid[2] = kp.gridDimZ;
        out.block[0] = kp.blockDimX;
        out.block[1] = kp.blockDimY;
        out.block[2] = kp.blockDimZ;
        out.shmem = kp.sharedMemBytes;
        for (size_t i = 0;; ++i) {
            size_t off = 0;
            size_t sz = 0;
            if (driver().param_info(kp.func, i, &off, &sz) != CUDA_SUCCESS) {
                break;
            }
            std::vector<unsigned char> bytes(sz);
            memcpy(bytes.data(), kp.kernelParams[i], sz);
            out.args.push_back(std::move(bytes));
        }
        ok = !out.args.empty();
    }
    if (graph != nullptr) {
        (void) cudaGraphDestroy(graph);
    }
    if (!ok) {
        (void) cudaGetLastError();
        return false;
    }

    // the pointer parameters: each 8-byte parameter that holds one of this call's pointers
    for (size_t i = 0; i < out.args.size(); ++i) {
        const std::vector<unsigned char> & b = out.args[i];
        if (b.size() != 8) {
            continue;
        }
        uint64_t v;
        memcpy(&v, b.data(), 8);
        if (v == (uint64_t)(uintptr_t) A) out.a_args.push_back(i);
        if (v == (uint64_t)(uintptr_t) B) out.b_args.push_back(i);
        if (v == (uint64_t)(uintptr_t) C) out.c_args.push_back(i);
    }
    return !out.a_args.empty() && !out.b_args.empty() && !out.c_args.empty();
}

// Learns the kernel of a shape from two captures: one chunk (chunk_n columns) and one twice as wide. The kernel
// must be the same; exactly one parameter may differ, the column count, and exactly one grid dimension, which must
// double. Anything else (another kernel, a second node, more differences) leaves the shape on the chunk loop.
bool learn_chunk(cudaStream_t stream, cublasHandle_t handle, int64_t M, int64_t K, int64_t chunk_n, const float * alpha,
                 const float * A, int64_t lda, const float * B, int64_t ldb, const float * beta, float * C, int64_t ldc,
                 chunk_kernel & out) {
    chunk_kernel one;
    chunk_kernel two;
    if (!capture_chunk(stream, handle, M, chunk_n, K, alpha, A, lda, B, ldb, beta, C, ldc, one) ||
        !capture_chunk(stream, handle, M, 2 * chunk_n, K, alpha, A, lda, B, ldb, beta, C, ldc, two)) {
        return false;
    }
    if (one.func != two.func || one.args.size() != two.args.size() || one.shmem != two.shmem) {
        return false;
    }
    for (int d = 0; d < 3; ++d) {
        if (one.block[d] != two.block[d]) {
            return false;
        }
    }

    size_t n_arg = 0;
    int n_diff = 0;
    for (size_t i = 0; i < one.args.size(); ++i) {
        if (one.args[i] != two.args[i]) {
            n_arg = i;
            ++n_diff;
        }
    }
    if (n_diff != 1 || one.args[n_arg].size() != two.args[n_arg].size()) {
        return false;
    }
    if (one.args[n_arg].size() != 4 && one.args[n_arg].size() != 8) {
        return false;
    }
    if (read_int(one.args[n_arg]) != chunk_n || read_int(two.args[n_arg]) != 2 * chunk_n) {
        return false;
    }

    int n_grid = -1;
    for (int d = 0; d < 3; ++d) {
        if (one.grid[d] == two.grid[d]) {
            continue;
        }
        if (n_grid >= 0 || two.grid[d] != 2 * one.grid[d]) {
            return false;
        }
        n_grid = d;
    }
    if (n_grid < 0) {
        return false;
    }

    out = std::move(one);
    out.ok = true;
    out.n_arg = n_arg;
    out.n_grid = n_grid;
    return true;
}

// One launch of the captured kernel over n_full chunks, with this call's pointers.
bool launch_wide(cudaStream_t stream, const chunk_kernel & k, int64_t n_full, int64_t chunk_n, const float * A,
                 const float * B, float * C) {
    std::vector<std::vector<unsigned char>> args = k.args;
    for (size_t i : k.a_args) write_ptr(args[i], A);
    for (size_t i : k.b_args) write_ptr(args[i], B);
    for (size_t i : k.c_args) write_ptr(args[i], C);
    write_int(args[k.n_arg], n_full * chunk_n);

    std::vector<void *> params(args.size());
    for (size_t i = 0; i < args.size(); ++i) {
        params[i] = args[i].data();
    }
    unsigned int grid[3] = { k.grid[0], k.grid[1], k.grid[2] };
    grid[k.n_grid] *= (unsigned int) n_full;

    return driver().launch(k.func, grid[0], grid[1], grid[2], k.block[0], k.block[1], k.block[2], k.shmem,
                           reinterpret_cast<CUstream>(stream), params.data(), nullptr) == CUDA_SUCCESS;
}

} // namespace

bool ggml_cuda_prefill_chunks_launch(cudaStream_t stream, cublasHandle_t handle, int64_t M, int64_t K, int64_t n_full,
                                     int64_t chunk_n, const float * alpha, const float * A, int64_t lda, const float * B,
                                     int64_t ldb, const float * beta, float * C, int64_t ldc) {
    static const bool enabled = [] {
        const char * e = getenv("GGML_CUDA_PREFILL_ROT_LAUNCH");
        return e == nullptr || e[0] != '0';
    }();
    if (!enabled || M != K || M > 256 || n_full < 1 || !driver().ok()) {
        return false;
    }

    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap) != cudaSuccess || cap != cudaStreamCaptureStatusNone) {
        (void) cudaGetLastError();
        return false;
    }
    cudaStream_t handle_stream = nullptr;
    if (cublasGetStream(handle, &handle_stream) != CUBLAS_STATUS_SUCCESS || handle_stream != stream) {
        return false;
    }

    const chunk_key key(M, K, lda, ldb, ldc, float_bits(*alpha), float_bits(*beta));
    auto & cache = chunk_cache();
    const auto it = cache.find(key);
    if (it != cache.end()) {
        return it->second.ok && launch_wide(stream, it->second, n_full, chunk_n, A, B, C);
    }

    // first use of the shape: issue the chunks exactly as the caller's loop does, then learn the kernel from captures
    for (int64_t i = 0; i < n_full; ++i) {
        const int64_t c = i * chunk_n;
        CUBLAS_CHECK(
            cublasSgemm(handle, CUBLAS_OP_T, CUBLAS_OP_N, M, chunk_n, K, alpha, A, lda, B + c*ldb, ldb, beta, C + c*ldc, ldc));
    }
    chunk_kernel k;
    k.ok = learn_chunk(stream, handle, M, K, chunk_n, alpha, A, lda, B, ldb, beta, C, ldc, k);
    cache.emplace(key, k);
    return true;
}
