// GDN front end (one program instead of ~22 ops) — reader of the qkv column cores.
// Per column tile c of qkv: Hc[c], Bp[c], B[c] = Y[c] (in-projection output), the 4 tap tiles; then Bp[c] <- B[c].
// Once: the history matrix MH (2 tiles: [Hc | Bp] halves) and the 4 shift matrices MS (8 tiles: tap j, halves).
// CT: 0 QT (qkv column tiles), then accessors Y, HC, BP, MH, MS, TAPS.  RT: 0..5 addrs, 6 c0, 7 c1
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

constexpr uint32_t c_MH = 0, c_MS = 1, c_HC = 2, c_BP = 3, c_B = 4, c_TAP = 5;

void kernel_main() {
    constexpr uint32_t QT = get_compile_time_arg_val(0);
    constexpr auto aY = TensorAccessorArgs<1>();
    constexpr auto aHC = TensorAccessorArgs<aY.next_compile_time_args_offset()>();
    constexpr auto aBP = TensorAccessorArgs<aHC.next_compile_time_args_offset()>();
    constexpr auto aMH = TensorAccessorArgs<aBP.next_compile_time_args_offset()>();
    constexpr auto aMS = TensorAccessorArgs<aMH.next_compile_time_args_offset()>();
    constexpr auto aTP = TensorAccessorArgs<aMS.next_compile_time_args_offset()>();
    const auto sY = TensorAccessor(aY, get_arg_val<uint32_t>(0));
    const auto sHC = TensorAccessor(aHC, get_arg_val<uint32_t>(1));
    const auto sBP = TensorAccessor(aBP, get_arg_val<uint32_t>(2));
    const auto sMH = TensorAccessor(aMH, get_arg_val<uint32_t>(3));
    const auto sMS = TensorAccessor(aMS, get_arg_val<uint32_t>(4));
    const auto sTP = TensorAccessor(aTP, get_arg_val<uint32_t>(5));
    const uint32_t c0 = get_arg_val<uint32_t>(6), c1 = get_arg_val<uint32_t>(7);
    Noc noc;
    CircularBuffer mh(c_MH), ms(c_MS), hc(c_HC), bp(c_BP), b(c_B), tap(c_TAP);
    const uint32_t tsz = get_tile_size(c_HC);
    mh.reserve_back(2);
    ms.reserve_back(8);
    for (uint32_t i = 0; i < 2; ++i) noc.async_read(sMH, mh, tsz, {.page_id = i}, {.offset_bytes = i * tsz});
    for (uint32_t i = 0; i < 8; ++i) noc.async_read(sMS, ms, tsz, {.page_id = i}, {.offset_bytes = i * tsz});
    noc.async_read_barrier();
    mh.push_back(2);
    ms.push_back(8);
    for (uint32_t c = c0; c < c1; ++c) {
        hc.reserve_back(1);
        bp.reserve_back(1);
        b.reserve_back(1);
        tap.reserve_back(4);
        noc.async_read(sHC, hc, tsz, {.page_id = c}, {.offset_bytes = 0});
        noc.async_read(sBP, bp, tsz, {.page_id = c}, {.offset_bytes = 0});
        noc.async_read(sY, b, tsz, {.page_id = c}, {.offset_bytes = 0});
        for (uint32_t j = 0; j < 4; ++j) {
            noc.async_read(sTP, tap, tsz, {.page_id = j * QT + c}, {.offset_bytes = j * tsz});
        }
        noc.async_read_barrier();
        // Bp[c] <- B[c] (the old Bp[c] is already in L1). From the CB's write pointer: a CB source in noc.async_write
        // means its read pointer, which this producer never advances
        noc_async_write(b.get_write_ptr(), sBP.get_noc_addr(c), tsz);
        noc_async_write_barrier();
        hc.push_back(1);
        bp.push_back(1);
        b.push_back(1);
        tap.push_back(4);
    }
}
