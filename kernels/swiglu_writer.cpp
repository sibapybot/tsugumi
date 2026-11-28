// Fused SwiGLU — writer: output tiles [t0, t1) to OUT by tile index (OUT: the down projection's input layout).
// CT: accessor OUT.  RT: 0 OUT addr, 1 t0, 2 t1
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

constexpr uint32_t c_O = 16;

void kernel_main() {
    constexpr auto aO = TensorAccessorArgs<0>();
    const auto sO = TensorAccessor(aO, get_arg_val<uint32_t>(0));
    const uint32_t t0 = get_arg_val<uint32_t>(1), t1 = get_arg_val<uint32_t>(2);
    Noc noc;
    CircularBuffer co(c_O);
    const uint32_t tsz = get_tile_size(c_O);
    for (uint32_t t = t0; t < t1; t += 4) {  // the compute kernel packs 4 tiles at a time
        const uint32_t n = (t1 - t < 4) ? t1 - t : 4;
        co.wait_front(n);
        for (uint32_t i = 0; i < n; ++i) {
            noc.async_write(co, sO, tsz, {.offset_bytes = i * tsz}, {.page_id = t + i});
        }
        noc.async_writes_flushed();
        co.pop_front(n);
    }
    noc.async_write_barrier();
}
