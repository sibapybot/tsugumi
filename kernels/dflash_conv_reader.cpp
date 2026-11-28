// DFlash2 grouped dynamic conv — reader. Per output channel tile c (32 channels = groups 2c, 2c+1 of 16):
//   H[c] (input), the two projection tiles holding groups 2c..2c+1 for taps 0 / 1 of this side (P tile
//   SIDE*20 + t*10 + c/16), the two base tiles (s, t) of channel tile c; once: the 16 group->channel expansion tiles E_k
//   and the previous-row shift SH.
// CT: 0 SIDE, 1 HT (channel tiles), then accessors H, P, BASE, E, SH.  RT: 0..4 addrs, 5 c0, 6 c1
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

constexpr uint32_t c_H = 0, c_P = 1, c_BASE = 2, c_E = 3, c_SH = 4;

void kernel_main() {
    constexpr uint32_t SIDE = get_compile_time_arg_val(0);
    constexpr uint32_t HT = get_compile_time_arg_val(1);
    constexpr auto aH = TensorAccessorArgs<2>();
    constexpr auto aP = TensorAccessorArgs<aH.next_compile_time_args_offset()>();
    constexpr auto aB = TensorAccessorArgs<aP.next_compile_time_args_offset()>();
    constexpr auto aE = TensorAccessorArgs<aB.next_compile_time_args_offset()>();
    constexpr auto aS = TensorAccessorArgs<aE.next_compile_time_args_offset()>();
    const auto sH = TensorAccessor(aH, get_arg_val<uint32_t>(0));
    const auto sP = TensorAccessor(aP, get_arg_val<uint32_t>(1));
    const auto sB = TensorAccessor(aB, get_arg_val<uint32_t>(2));
    const auto sE = TensorAccessor(aE, get_arg_val<uint32_t>(3));
    const auto sS = TensorAccessor(aS, get_arg_val<uint32_t>(4));
    const uint32_t c0 = get_arg_val<uint32_t>(5), c1 = get_arg_val<uint32_t>(6);
    Noc noc;
    CircularBuffer h(c_H), p(c_P), b(c_BASE), e(c_E), sh(c_SH);
    const uint32_t tsz = get_tile_size(c_H);
    e.reserve_back(16);
    for (uint32_t k = 0; k < 16; ++k) noc.async_read(sE, e, tsz, {.page_id = k}, {.offset_bytes = k * tsz});
    sh.reserve_back(1);
    noc.async_read(sS, sh, tsz, {.page_id = 0}, {.offset_bytes = 0});
    noc.async_read_barrier();
    e.push_back(16);
    sh.push_back(1);
    for (uint32_t c = c0; c < c1; ++c) {
        h.reserve_back(1);
        p.reserve_back(2);
        b.reserve_back(2);
        noc.async_read(sH, h, tsz, {.page_id = c}, {.offset_bytes = 0});
        for (uint32_t t = 0; t < 2; ++t) {
            noc.async_read(sP, p, tsz, {.page_id = SIDE * 20 + t * 10 + c / 16}, {.offset_bytes = t * tsz});
            noc.async_read(sB, b, tsz, {.page_id = (SIDE * 2 + t) * HT + c}, {.offset_bytes = t * tsz});
        }
        noc.async_read_barrier();
        h.push_back(1);
        p.push_back(2);
        b.push_back(2);
    }
}
