// GDN front end — compute of the qkv column cores (bf16 dst: the selection matmuls are exact).
//   Hn  = MH0 @ Hc[c] + MH1 @ Bp[c]                                   (new conv history rows; written back to Hc)
//   X[c] = silu( sum_j tap_j * (MS_j0 @ Hn + MS_j1 @ B[c]) )           (causal conv over [history; block] rows)
// RT: 0 number of column tiles
#include <stdint.h>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"

constexpr uint32_t c_MH = 0, c_MS = 1, c_HC = 2, c_BP = 3, c_B = 4, c_TAP = 5, c_HN = 6, c_HO = 16, c_X = 17;

void kernel_main() {
    const uint32_t n = get_arg_val<uint32_t>(0);
    compute_kernel_hw_startup(c_MH, c_HC, c_HN);
    cb_wait_front(c_MH, 2);
    cb_wait_front(c_MS, 8);
    for (uint32_t i = 0; i < n; ++i) {
        cb_wait_front(c_HC, 1);
        cb_wait_front(c_BP, 1);
        // 1. new history rows
        tile_regs_acquire();
        reconfig_data_format(c_HC, c_MH);
        matmul_init(c_MH, c_HC);
        matmul_tiles(c_MH, c_HC, 0, 0, 0);
        matmul_init(c_MH, c_BP);
        matmul_tiles(c_MH, c_BP, 1, 0, 0);
        tile_regs_commit();
        tile_regs_wait();
        cb_reserve_back(c_HN, 1);
        cb_reserve_back(c_HO, 1);
        pack_reconfig_data_format(c_HN);
        pack_tile(0, c_HN);
        pack_tile(0, c_HO);
        cb_push_back(c_HN, 1);
        cb_push_back(c_HO, 1);
        tile_regs_release();
        cb_pop_front(c_HC, 1);
        cb_pop_front(c_BP, 1);
        // 2. conv taps (dst 1..4), sum, silu
        cb_wait_front(c_HN, 1);
        cb_wait_front(c_B, 1);
        cb_wait_front(c_TAP, 4);
        tile_regs_acquire();
        for (uint32_t j = 0; j < 4; ++j) {
            reconfig_data_format(c_HN, c_MS);
            matmul_init(c_MS, c_HN);
            matmul_tiles(c_MS, c_HN, 2 * j, 0, 1 + j);
            matmul_init(c_MS, c_B);
            matmul_tiles(c_MS, c_B, 2 * j + 1, 0, 1 + j);
            reconfig_data_format_srcb(c_TAP);
            mul_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(c_TAP);
            mul_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(c_TAP, j, 1 + j);
        }
        add_binary_tile_init();
        add_binary_tile(1, 2, 1);
        add_binary_tile(1, 3, 1);
        add_binary_tile(1, 4, 1);
        silu_tile_init();
        silu_tile(1);
        tile_regs_commit();
        tile_regs_wait();
        cb_reserve_back(c_X, 1);
        pack_tile(1, c_X);
        cb_push_back(c_X, 1);
        tile_regs_release();
        cb_pop_front(c_HN, 1);
        cb_pop_front(c_B, 1);
        cb_pop_front(c_TAP, 4);
    }
}
