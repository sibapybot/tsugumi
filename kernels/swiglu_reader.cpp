// Fused SwiGLU for the MLP — reader: gate / up tiles [t0, t1) of the K = intermediate dimension, read by tile index
// from the (L1 width-sharded) outputs of the gate / up matmuls, B tiles at a time.
// CT: 0 B (tiles per batch), then accessors G, U.  RT: 0 G addr, 1 U addr, 2 t0, 3 t1
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

constexpr uint32_t c_G = 0, c_U = 1;

void kernel_main() {
    constexpr uint32_t B = get_compile_time_arg_val(0);
    constexpr auto aG = TensorAccessorArgs<1>();
    constexpr auto aU = TensorAccessorArgs<aG.next_compile_time_args_offset()>();
    const auto sG = TensorAccessor(aG, get_arg_val<uint32_t>(0));
    const auto sU = TensorAccessor(aU, get_arg_val<uint32_t>(1));
    const uint32_t t0 = get_arg_val<uint32_t>(2), t1 = get_arg_val<uint32_t>(3);
    Noc noc;
    CircularBuffer cg(c_G), cu(c_U);
    const uint32_t tsz = get_tile_size(c_G);
    for (uint32_t t = t0; t < t1; t += B) {
        const uint32_t n = (t1 - t < B) ? t1 - t : B;
        cg.reserve_back(n);
        cu.reserve_back(n);
        for (uint32_t i = 0; i < n; ++i) {
            noc.async_read(sG, cg, tsz, {.page_id = t + i}, {.offset_bytes = i * tsz});
            noc.async_read(sU, cu, tsz, {.page_id = t + i}, {.offset_bytes = i * tsz});
        }
        noc.async_read_barrier();
        cg.push_back(n);
        cu.push_back(n);
    }
}
