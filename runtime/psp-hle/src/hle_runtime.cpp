#include "psp_hle/audio_hle.hpp"
#include "psp_hle/ctrl_hle.hpp"
#include "psp_hle/display_hle.hpp"
#include "psp_hle/ge_hle.hpp"
#include "psp_hle/nid_table.hpp"
#include "psp_hle/recomp_abi.hpp"
#include "psp_hle/utility_hle.hpp"

namespace psp_hle {

void initialize_runtime(bool strict_nid_logging) {
    NidTable::global().set_strict_logging(strict_nid_logging);
    init_display_hle();
    init_ctrl_hle();
    init_audio_hle();
    init_ge_hle();
    init_utility_hle();
    register_display_hle();
    register_ctrl_hle();
    register_audio_hle();
    register_ge_hle();
    register_utility_hle();
}

} // namespace psp_hle
