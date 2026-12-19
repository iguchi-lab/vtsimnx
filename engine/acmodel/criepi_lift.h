#pragma once

#include <cstdlib>
#include <string_view>

namespace acmodel {
// vtsimNX policy (#126, #374). Only an explicit 0 disables the guard.
inline double criepiMinimumLiftK() {
    const char* flag = std::getenv("VTSIMNX_CRIEPI_LIFT_GUARD");
    return flag && std::string_view(flag) == "0" ? 0.0 : 5.0;
}
}
