// The original four-family guard remains the FE0/diagnostic primitive.
// V4 writes five independent statuses in preallocated buffers. Test them on the
// same stream, after the store, with no concatenation, readback or extra launch.
#include "oscar_common.h"

using namespace oscar_ascend_device;

extern "C" __global__ __aicore__ void oscar_status_guard_final_kernel(
    GM_ADDR a, GM_ADDR b, GM_ADDR c, GM_ADDR d, GM_ADDR e,
    int64_t na, int64_t nb, int64_t nc, int64_t nd, int64_t ne) {
    constexpr int32_t tile = 1024;
    TPipe pipe;
    TBuf<TPosition::VECCALC> integersBuf, floatsBuf, reduceBuf, scalarBuf;
    pipe.InitBuffer(integersBuf, tile * 4);
    pipe.InitBuffer(floatsBuf, tile * 4);
    pipe.InitBuffer(reduceBuf, tile * 4);
    pipe.InitBuffer(scalarBuf, 32);
    auto integers = integersBuf.Get<int32_t>();
    auto floats = floatsBuf.Get<float>();
    auto reduce = reduceBuf.Get<float>();
    auto scalar = scalarBuf.Get<float>();
    GM_ADDR pointers[5] = {a, b, c, d, e};
    const int64_t counts[5] = {na, nb, nc, nd, ne};
    const int32_t block = GetBlockIdx();
    const int32_t blocks = GetBlockNum();
    for (int32_t segment = 0; segment < 5; ++segment) {
        // Most decode families fit in a single tile. Rotate their first
        // owner so that four cores share them instead of serializing on core 0.
        // Both a[0] and e[0] must be validated by their writer, core 0.
        const int32_t owner = segment == 4 ? 0 : segment % blocks;
        const int32_t lane = block >= owner ? block - owner : block + blocks - owner;
        const int64_t first = lane * tile;
        if (first >= counts[segment]) continue;
        GlobalTensor<int32_t> source;
        source.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(pointers[segment]));
        for (int64_t start = first; start < counts[segment]; start += blocks * tile) {
            const int64_t left = counts[segment] - start;
            const int32_t count = left < tile ? static_cast<int32_t>(left) : tile;
            DataCopyExtParams copy{1, static_cast<uint32_t>(count * 4), 0, 0, 0};
            DataCopyPadExtParams<int32_t> padding{false, 0, 0, 0};
            DataCopyPad(integers, source[start], copy, padding);
            Fence<HardEvent::MTE2_V>();
            // Same predicate as status_guard. Convert before abs to include
            // INT32_MIN, and reduce only valid elements of the last DMA.
            Cast(floats, integers, RoundMode::CAST_NONE, count);
            PipeBarrier<PIPE_V>();
            Abs(floats, floats, count);
            PipeBarrier<PIPE_V>();
            ReduceMax(scalar, floats, reduce, count);
            Fence<HardEvent::V_S>();
            if (scalar.GetValue(0) != 0.0F) Trap();
            Fence<HardEvent::V_MTE2>();
        }
    }
    // Preserve both idempotent writes of the old pair of guards. The schema
    // declares both aliases, keeping dependencies visible in captured graphs.
    if (block == 0) {
        integers.SetValue(0, 0);
        Fence<HardEvent::S_MTE3>();
        DataCopyExtParams copy{1, 4, 0, 0, 0};
        for (int32_t segment = 0; segment <= 4; segment += 4) {
            if (counts[segment] == 0) continue;
            GlobalTensor<int32_t> output;
            output.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(pointers[segment]));
            DataCopyPad(output, integers, copy);
        }
        Fence<HardEvent::MTE3_S>();
    }
}

#ifndef ASCENDC_CPU_DEBUG
extern "C" void oscar_status_guard_final_launch(
    void* stream, void* a, void* b, void* c, void* d, void* e,
    int64_t na, int64_t nb, int64_t nc, int64_t nd, int64_t ne) {
    oscar_status_guard_final_kernel<<<4, nullptr, stream>>>(
        static_cast<uint8_t*>(a), static_cast<uint8_t*>(b), static_cast<uint8_t*>(c),
        static_cast<uint8_t*>(d), static_cast<uint8_t*>(e), na, nb, nc, nd, ne);
}
#endif
