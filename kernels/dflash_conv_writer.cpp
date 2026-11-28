// DFlash2 grouped dynamic conv — writer: output channel tiles (OUT may be width-sharded). CT: accessor OUT. RT: addr, c0, c1
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

constexpr uint32_t c_OUT = 16;

void kernel_main() {
    constexpr auto aO = TensorAccessorArgs<0>();
    const auto sO = TensorAccessor(aO, get_arg_val<uint32_t>(0));
    const uint32_t c0 = get_arg_val<uint32_t>(1), c1 = get_arg_val<uint32_t>(2);
    Noc noc;
    CircularBuffer o(c_OUT);
    const uint32_t tsz = get_tile_size(c_OUT);
    for (uint32_t c = c0; c < c1; ++c) {
        o.wait_front(1);
        noc.async_write(o, sO, tsz, {.offset_bytes = 0}, {.page_id = c});
        noc.async_writes_flushed();
        o.pop_front(1);
    }
    noc.async_write_barrier();
}
