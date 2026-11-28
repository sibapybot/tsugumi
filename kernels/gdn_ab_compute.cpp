// GDN front end — decay / beta (fp32 dst): u = a|b + bias;  GE = exp(softplus(u) * coef);  BE = sigmoid(u)
// (softplus beta 1, threshold 20, as ttnn.softplus). CT: 0 NT
#include <stdint.h>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/eltwise_unary/softplus.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"

constexpr uint32_t c_A = 0, c_BIAS = 1, c_COEF = 2, c_GE = 16, c_BE = 17;

FORCE_INLINE void load_u(uint32_t k) {  // dst 0 = a|b + bias
    reconfig_data_format_srca(c_A);
    copy_init(c_A);
    copy_tile(c_A, k, 0);
    reconfig_data_format_srca(c_BIAS);
    copy_init(c_BIAS);
    copy_tile(c_BIAS, k, 1);
    add_binary_tile_init();
    add_binary_tile(0, 1, 0);
}

void kernel_main() {
    constexpr uint32_t NT = get_compile_time_arg_val(0);
    compute_kernel_hw_startup(c_A, c_GE);
    cb_wait_front(c_A, NT);
    cb_wait_front(c_BIAS, NT);
    cb_wait_front(c_COEF, NT);
    for (uint32_t k = 0; k < NT; ++k) {
        tile_regs_acquire();
        load_u(k);
        softplus_tile_init();
        softplus_tile(0, 0x3f800000u, 0x3f800000u, 0x41a00000u);
        reconfig_data_format_srca(c_COEF);
        copy_init(c_COEF);
        copy_tile(c_COEF, k, 2);
        mul_binary_tile_init();
        mul_binary_tile(0, 2, 0);
        exp_tile_init();
        exp_tile(0);
        tile_regs_commit();
        tile_regs_wait();
        cb_reserve_back(c_GE, 1);
        pack_reconfig_data_format(c_GE);
        pack_tile(0, c_GE);
        cb_push_back(c_GE, 1);
        tile_regs_release();

        tile_regs_acquire();
        load_u(k);
        sigmoid_tile_init();
        sigmoid_tile(0);
        tile_regs_commit();
        tile_regs_wait();
        cb_reserve_back(c_BE, 1);
        pack_reconfig_data_format(c_BE);
        pack_tile(0, c_BE);
        cb_push_back(c_BE, 1);
        tile_regs_release();
    }
}
