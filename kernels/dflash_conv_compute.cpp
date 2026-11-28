// DFlash2 grouped dynamic conv — compute (fp32 dst). Per channel tile c:
//   Hs  = SH @ H                          (row r <- row r-1 inside each 8-row block, 0 at a block's first row)
//   C_t = P_t @ E_{c%16} + BASE_t          (per-row coefficients of the 32 channels: groups 2c, 2c+1 expanded x16)
//   OUT = C_0 * H + C_1 * Hs
// RT: 0 c0, 1 c1
#include <stdint.h>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"

constexpr uint32_t c_H = 0, c_P = 1, c_BASE = 2, c_E = 3, c_SH = 4, c_HS = 5, c_OUT = 16;

void kernel_main() {
    const uint32_t c0 = get_arg_val<uint32_t>(0), c1 = get_arg_val<uint32_t>(1);
    compute_kernel_hw_startup(c_SH, c_H, c_HS);
    cb_wait_front(c_E, 16);
    cb_wait_front(c_SH, 1);
    for (uint32_t c = c0; c < c1; ++c) {
        cb_wait_front(c_H, 1);
        cb_wait_front(c_P, 2);
        cb_wait_front(c_BASE, 2);
        tile_regs_acquire();
        reconfig_data_format(c_H, c_SH);
        matmul_init(c_SH, c_H);
        matmul_tiles(c_SH, c_H, 0, 0, 0);
        tile_regs_commit();
        tile_regs_wait();
        cb_reserve_back(c_HS, 1);
        pack_reconfig_data_format(c_HS);
        pack_tile(0, c_HS);
        cb_push_back(c_HS, 1);
        tile_regs_release();
        cb_wait_front(c_HS, 1);

        tile_regs_acquire();
        const uint32_t k = c % 16;
        for (uint32_t t = 0; t < 2; ++t) {
            reconfig_data_format(c_E, c_P);
            matmul_init(c_P, c_E);
            matmul_tiles(c_P, c_E, t, k, t);
            reconfig_data_format_srcb(c_BASE);
            add_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(c_BASE);
            add_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(c_BASE, t, t);
            const uint32_t src = t == 0 ? c_H : c_HS;
            reconfig_data_format_srcb(src);
            mul_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(src);
            mul_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(src, 0, t);
        }
        add_binary_tile_init();
        add_binary_tile(0, 1, 0);
        tile_regs_commit();
        tile_regs_wait();
        cb_reserve_back(c_OUT, 1);
        pack_reconfig_data_format(c_OUT);
        pack_tile(0, c_OUT);
        cb_push_back(c_OUT, 1);
        tile_regs_release();
        cb_pop_front(c_H, 1);
        cb_pop_front(c_P, 2);
        cb_pop_front(c_BASE, 2);
        cb_pop_front(c_HS, 1);
    }
}
