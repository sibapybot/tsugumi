// GDN front end — writer of the qkv column cores: Hc[c] <- new history, X[c] <- conv output.
// CT: accessors HC, X.  RT: 0 HC addr, 1 X addr, 2 c0, 3 c1
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

constexpr uint32_t c_HO = 16, c_X = 17;

void kernel_main() {
    constexpr auto aHC = TensorAccessorArgs<0>();
    constexpr auto aX = TensorAccessorArgs<aHC.next_compile_time_args_offset()>();
    const auto sHC = TensorAccessor(aHC, get_arg_val<uint32_t>(0));
    const auto sX = TensorAccessor(aX, get_arg_val<uint32_t>(1));
    const uint32_t c0 = get_arg_val<uint32_t>(2), c1 = get_arg_val<uint32_t>(3);
    Noc noc;
    CircularBuffer ho(c_HO), x(c_X);
    const uint32_t tsz = get_tile_size(c_X);
    for (uint32_t c = c0; c < c1; ++c) {
        ho.wait_front(1);
        noc.async_write(ho, sHC, tsz, {.offset_bytes = 0}, {.page_id = c});
        x.wait_front(1);
        noc.async_write(x, sX, tsz, {.offset_bytes = 0}, {.page_id = c});
        noc.async_writes_flushed();
        ho.pop_front(1);
        x.pop_front(1);
    }
    noc.async_write_barrier();
}
