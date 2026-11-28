// Fused SwiGLU — compute: OUT = silu(G) * U per tile.  RT: 0 number of tiles
#include <stdint.h>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"

constexpr uint32_t c_G = 0, c_U = 1, c_O = 16;
constexpr uint32_t NB = 4;  // tiles per register batch: G in dst 0..3, U in dst 4..7 (8 bf16 tiles in half of dst)

void kernel_main() {
    const uint32_t n = get_arg_val<uint32_t>(0);
    compute_kernel_hw_startup(c_G, c_O);
    for (uint32_t i = 0; i < n; i += NB) {
        const uint32_t b = (n - i < NB) ? n - i : NB;
        cb_wait_front(c_G, b);
        cb_wait_front(c_U, b);
        tile_regs_acquire();
        copy_init(c_G);
        for (uint32_t j = 0; j < b; ++j) {
            copy_tile(c_G, j, j);
        }
        silu_tile_init();
        for (uint32_t j = 0; j < b; ++j) {
            silu_tile(j);
        }
        copy_init(c_U);
        for (uint32_t j = 0; j < b; ++j) {
            copy_tile(c_U, j, NB + j);
        }
        mul_binary_tile_init();
        for (uint32_t j = 0; j < b; ++j) {
            mul_binary_tile(j, NB + j, j);
        }
        tile_regs_commit();
        tile_regs_wait();
        cb_reserve_back(c_O, b);
        for (uint32_t j = 0; j < b; ++j) {
            pack_tile(j, c_O);
        }
        cb_push_back(c_O, b);
        tile_regs_release();
        cb_pop_front(c_G, b);
        cb_pop_front(c_U, b);
    }
}
