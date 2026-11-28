// GDN front end — reader of the decay / beta core: a|b tiles of Y (bf16), bias and coefficient tiles (fp32).
// CT: 0 NT (tiles), 1 first Y tile, then accessors Y, BIAS, COEF.  RT: 0..2 addrs
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

constexpr uint32_t c_A = 0, c_BIAS = 1, c_COEF = 2;

void kernel_main() {
    constexpr uint32_t NT = get_compile_time_arg_val(0);
    constexpr uint32_t Y0 = get_compile_time_arg_val(1);
    constexpr auto aY = TensorAccessorArgs<2>();
    constexpr auto aB = TensorAccessorArgs<aY.next_compile_time_args_offset()>();
    constexpr auto aC = TensorAccessorArgs<aB.next_compile_time_args_offset()>();
    const auto sY = TensorAccessor(aY, get_arg_val<uint32_t>(0));
    const auto sB = TensorAccessor(aB, get_arg_val<uint32_t>(1));
    const auto sC = TensorAccessor(aC, get_arg_val<uint32_t>(2));
    Noc noc;
    CircularBuffer a(c_A), bi(c_BIAS), co(c_COEF);
    const uint32_t t16 = get_tile_size(c_A), t32 = get_tile_size(c_BIAS);
    a.reserve_back(NT);
    bi.reserve_back(NT);
    co.reserve_back(NT);
    for (uint32_t k = 0; k < NT; ++k) {
        noc.async_read(sY, a, t16, {.page_id = Y0 + k}, {.offset_bytes = k * t16});
        noc.async_read(sB, bi, t32, {.page_id = k}, {.offset_bytes = k * t32});
        noc.async_read(sC, co, t32, {.page_id = k}, {.offset_bytes = k * t32});
    }
    noc.async_read_barrier();
    a.push_back(NT);
    bi.push_back(NT);
    co.push_back(NT);
}
