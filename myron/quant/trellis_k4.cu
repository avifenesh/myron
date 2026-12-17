// Experimental EXL3 MUL1 search for 256-value rings. The first half pass
// only needs minima. Store one four-bit decision per state when tracing.
// Codebook and tie order follow ExLlamaV3 1.7.4 (see EXLLAMAV3-LICENSE.txt).
#include <cuda_fp16.h>
#include <cuda_pipeline_primitives.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstring>

namespace {
constexpr int threads = 1024;
constexpr int states = 4096;
constexpr int steps = 256;
constexpr int pairs = states / 2;

__device__ __forceinline__ half value(unsigned code) {
    const auto u = __dp4a(code * 0x83dcd12du, 0x01010101u, 0x6400u);
    return __hfma(__ushort_as_half(u), __ushort_as_half(0x1eee), __ushort_as_half(0xc931));
}

// Preserve the reference's 32-warp argmin tree on equal rounded costs.
// The same five-bit reversal inverts each field.
__device__ __forceinline__ unsigned reverse5(unsigned n) {
    return __brev(n) >> 27;
}

// One warp writes two transposed 8x8 matrices. The eight rows that
// constitute consecutive predecessor branches are contiguous on read.
__device__ __forceinline__ unsigned slot(unsigned e) {
    const unsigned g = e & 255;
    const unsigned row = (g & 240) | ((g & 12) >> 1) | (g & 1) | ((g & 2) << 2);
    return (e & 2048) | ((row ^ ((g >> 4) & 7)) << 3) | ((e >> 8) & 7);
}

__device__ __forceinline__ unsigned logical() {
    const unsigned t = threadIdx.x;
    return (t & 512) | ((t & 28) << 4) | ((t >> 3) & 60) | (t & 3);
}

__device__ __forceinline__ unsigned best_edge(const half* cost, unsigned* minima) {
    unsigned best = 0x7c00ffff;
    #pragma unroll
    for (unsigned e = threadIdx.x; e < states; e += threads) {
        const unsigned tie = reverse5(e >> 5) << 10 | reverse5(e) << 5 | e >> 10;
        best = min(best, (static_cast<unsigned>(__half_as_ushort(cost[slot(e)])) << 16) | tie);
    }
    best = __reduce_min_sync(0xffffffff, best);
    if ((threadIdx.x & 31) == 0) minima[threadIdx.x / 32] = best;
    __syncthreads();
    if (threadIdx.x < 32) {
        best = __reduce_min_sync(0xffffffff, minima[threadIdx.x]);
        if (!threadIdx.x) {
            minima[0] = best >= 0x7c000000 ? 0 :
                ((best & 3) << 10) | (reverse5(best >> 10) << 5) | reverse5(best >> 5);
        }
    }
    __syncthreads();
    return minima[0];
}

__device__ __forceinline__ unsigned bits(half2 x) {
    unsigned result;
    memcpy(&result, &x, sizeof(x));
    return result;
}

template<bool save, bool first>
__device__ __forceinline__ void advance(
    const half2 (&levels)[2][16], half2 x, const half* prev, half2* next,
    uint8_t* decisions, int start) {
    // Four adjacent outgoing states share all 16 predecessors. Keep both
    // half2 minima live so one load supplies the two independent chains.
    const unsigned group = logical() >> 2;
    const half2 inf = __half2half2(__ushort_as_half(0x7c00));
    half2 best[2] = {inf, inf};
    uint4 pred;
    unsigned branch[2] = {0, 0};
    #pragma unroll
    for (unsigned b = 0; b < 16; ++b) {
        const int from = b * 256 + group;
        half2 base;
        if constexpr (!first) {
            if (!(b & 7)) pred = *reinterpret_cast<const uint4*>(prev + slot(from));
            half2 p;
            const unsigned lanes = (b & 6) == 0 ? pred.x : (b & 6) == 2 ? pred.y :
                                   (b & 6) == 4 ? pred.z : pred.w;
            memcpy(&p, &lanes, sizeof(p));
            base = (b & 1) ? __high2half2(p) : __low2half2(p);
        }
        #pragma unroll
        for (int part = 0; part < 2; ++part) {
            const auto d = __hsub2(levels[part][b], x);
            half2 score;
            if constexpr (first) {
                score = start < 0 || from == start ? __hmul2(d, d) : inf;
            } else {
                score = __hfma2(d, d, base);
            }
            if constexpr (save) {
                // A strict comparison retains the smallest predecessor on ties.
                const unsigned mask = __hlt2_mask(score, best[part]);
                branch[part] = (branch[part] & ~mask) | ((b * 0x00010001u) & mask);
            }
            best[part] = __hmin2(score, best[part]);
        }
    }
    const unsigned t = threadIdx.x;
    const unsigned col = (t >> 5) & 15;
    const unsigned row = ((t & 512) << 2) | (col << 7) | (((t & 15) ^ (col & 7)) << 3);
    const unsigned address = __cvta_generic_to_shared(reinterpret_cast<half*>(next) + row);
    asm volatile("stmatrix.sync.aligned.m8n8.x2.trans.shared.b16 [%0], {%1, %2};"
                 :: "r"(address), "r"(bits(best[0])), "r"(bits(best[1])) : "memory");
    if constexpr (save) {
        const unsigned lanes = branch[0] | (branch[1] << 8);
        reinterpret_cast<uint16_t*>(decisions)[threadIdx.x] = (lanes & 0xf0fu) | (lanes >> 12);
    }
    __syncthreads();
}

template<int len, bool emit>
__device__ __forceinline__ unsigned trace(const uint8_t* decisions, unsigned edge,
                                           uint2* staging, uint16_t* path) {
    // Fetch the next four decision rows while tracing the current four.
    constexpr int rows = threads * sizeof(uint2) / pairs;
    static_assert(len % rows == 0);
    const auto* history = reinterpret_cast<const uint2*>(decisions);
    const unsigned tid = threadIdx.x;
    __pipeline_memcpy_async(staging + tid, history + (len / rows - 1) * threads + tid, sizeof(uint2));
    __pipeline_commit();
    unsigned slot = 0;
    #pragma unroll 1
    for (int i = len - rows; i >= 0; i -= rows) {
        __pipeline_wait_prior(0);
        __syncthreads();
        const auto* bytes = reinterpret_cast<const uint8_t*>(staging + slot);
        slot ^= threads;
        if (i) {
            __pipeline_memcpy_async(staging + slot + tid, history + (i / rows - 1) * threads + tid, sizeof(uint2));
            __pipeline_commit();
        }
        if (!tid) {
            #pragma unroll
            for (int j = rows - 1; j >= 0; --j) {
                const unsigned physical = (edge & 2048) | ((edge & 1792) >> 4) |
                                          ((edge & 240) << 3) | (edge & 15);
                const unsigned packed = bytes[j * pairs + (physical >> 1)];
                const unsigned b = (packed >> (4 * (edge & 1))) & 15u;
                const unsigned code = (b << 12) | edge;
                edge = code >> 4;
                if constexpr (emit) path[i + j] = code;
            }
        }
    }
    __syncthreads();
    return edge;
}

__device__ __forceinline__ void anchored(const half* tile, half* costs, uint8_t* decisions, unsigned anchor) {
    // Three nibbles replace the whole 12-bit state. Until then every
    // reachable edge has exactly one predecessor: the next anchor nibble.
    const unsigned edge = logical() << 2;
    const unsigned prefix = (anchor << 12) | edge;
    const half d0 = __hsub(value((prefix >> 8) & 65535u), tile[0]);
    const half d1 = __hsub(value((prefix >> 4) & 65535u), tile[1]);
    const half cost = __hfma(d1, d1, __hmul(d0, d0));
    #pragma unroll
    for (unsigned j = 0; j < 4; ++j) {
        const half d2 = __hsub(value((prefix & 65535u) | j), tile[2]);
        costs[slot(edge | j)] = __hfma(d2, d2, cost);
    }
    #pragma unroll
    for (unsigned j = 0; j < 3; ++j) {
        reinterpret_cast<uint16_t*>(decisions + j * pairs)[threadIdx.x] =
            ((anchor >> (8 - 4 * j)) & 15) * 0x1111u;
    }
    __syncthreads();
}

__global__ __launch_bounds__(threads, 1) void search_k4(
    const float* input, float* decoded, uint16_t* codes, uint8_t* history, int* invalid, int count) {
    __shared__ __align__(16) half costs[2][states];
    __shared__ __align__(4) half tile[steps];
    __shared__ unsigned minima[32];
    __shared__ int anchor;
    __shared__ uint2 staging[2 * threads];
    __shared__ uint16_t path[steps];
    uint8_t* const decisions = history + static_cast<size_t>(blockIdx.x) * pairs * steps;
    half2 levels[2][16];
    #pragma unroll
    for (int part = 0; part < 2; ++part) {
        #pragma unroll
        for (int b = 0; b < 16; ++b) {
            const unsigned code = b * states + 4 * logical() + 2 * part;
            levels[part][b] = __halves2half2(value(code), value(code + 1));
        }
    }
    // One history slice per persistent block, never indexed by input tile.
    for (size_t i = blockIdx.x; i < static_cast<size_t>(count); i += gridDim.x) {
        const size_t base = i * steps;
        if (threadIdx.x < steps) tile[threadIdx.x] = __float2half_rn(input[base + threadIdx.x]);
        __syncthreads();
        // Advance two positions at a time: the two shared-memory addresses
        // are constant offsets, and both inputs arrive in a single load.
        const auto* words = reinterpret_cast<const half2*>(tile);
        auto* even = reinterpret_cast<half2*>(costs[0]);
        auto* odd = reinterpret_cast<half2*>(costs[1]);
        advance<false, true>(levels, __low2half2(words[64]), nullptr, even, nullptr, -1);
        advance<false, false>(levels, __high2half2(words[64]), costs[0], odd, nullptr, -1);
        #pragma unroll 1
        for (int j = 65; j < steps / 2; ++j) {
            const half2 x = words[j];
            advance<false, false>(levels, __low2half2(x), costs[1], even, nullptr, -1);
            advance<false, false>(levels, __high2half2(x), costs[0], odd, nullptr, -1);
        }
        #pragma unroll 1
        for (int j = 0; j < steps / 4; ++j) {
            const half2 x = words[j];
            advance<true, false>(levels, __low2half2(x), costs[1], even, decisions + 2 * j * pairs, -1);
            advance<true, false>(levels, __high2half2(x), costs[0], odd, decisions + (2 * j + 1) * pairs, -1);
        }
        const unsigned last = best_edge(costs[1], minima);
        const unsigned start = trace<steps / 2, false>(decisions, last, staging, nullptr);
        if (!threadIdx.x) {
            if (!__hlt(costs[1][slot(last)], __ushort_as_half(0x7c00))) atomicOr(invalid, 1);
            anchor = start;
        }
        __syncthreads();
        anchored(tile, costs[0], decisions, anchor);
        advance<true, false>(levels, __high2half2(words[1]), costs[0], odd, decisions + 3 * pairs, anchor);
        #pragma unroll 1
        for (int j = 2; j < steps / 2; ++j) {
            const half2 x = words[j];
            advance<true, false>(levels, __low2half2(x), costs[1], even, decisions + 2 * j * pairs, anchor);
            advance<true, false>(levels, __high2half2(x), costs[0], odd, decisions + (2 * j + 1) * pairs, anchor);
        }
        const int origin = trace<steps, true>(decisions, anchor, staging, path);
        if (!threadIdx.x) {
            if (!__hlt(costs[1][slot(anchor)], __ushort_as_half(0x7c00))) atomicOr(invalid, 2);
            if (origin != anchor) atomicOr(invalid, 4);
        }
        if (threadIdx.x < steps) {
            const unsigned code = path[threadIdx.x];
            codes[base + threadIdx.x] = code;
            decoded[base + threadIdx.x] = __half2float(value(code));
        }
        __syncthreads();
    }
}
}  // namespace

extern "C" int drinkme_k4_mul1_v1(const float* x, float* y, uint16_t* codes, uint8_t* history,
                                   int* invalid, int count, int slots, cudaStream_t stream) {
    if (count < 0 || slots < 1 || !x || !y || !codes || !history || !invalid)
        return cudaErrorInvalidValue;
    if (count) search_k4<<<count < slots ? count : slots, threads, 0, stream>>>(
        x, y, codes, history, invalid, count);
    return cudaPeekAtLastError();
}
