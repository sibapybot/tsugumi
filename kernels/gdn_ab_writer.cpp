// GDN front end — writer of the decay / beta core. CT: 0 NT, then accessors GE, BE.  RT: 0, 1 addrs
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

constexpr uint32_t c_GE = 16, c_BE = 17;

void kernel_main() {
    constexpr uint32_t NT = get_compile_time_arg_val(0);
    constexpr auto aG = TensorAccessorArgs<1>();
    constexpr auto aB = TensorAccessorArgs<aG.next_compile_time_args_offset()>();
    const auto sG = TensorAccessor(aG, get_arg_val<uint32_t>(0));
    const auto sB = TensorAccessor(aB, get_arg_val<uint32_t>(1));
    Noc noc;
    CircularBuffer ge(c_GE), be(c_BE);
    const uint32_t tsz = get_tile_size(c_GE);
    for (uint32_t k = 0; k < NT; ++k) {
        ge.wait_front(1);
        noc.async_write(ge, sG, tsz, {.offset_bytes = 0}, {.page_id = k});
        be.wait_front(1);
        noc.async_write(be, sB, tsz, {.offset_bytes = 0}, {.page_id = k});
        noc.async_writes_flushed();
        ge.pop_front(1);
        be.pop_front(1);
    }
    noc.async_write_barrier();
}
