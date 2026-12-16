#pragma once
#include <cstddef>

namespace ventilation {
struct PressureLinearStats {
    std::size_t calls = 0, alternate = 0, rectangular = 0, asymmetric = 0;
    double ms = 0;
    void add(const PressureLinearStats& a) {
        calls += a.calls;
        alternate += a.alternate;
        rectangular += a.rectangular;
        asymmetric += a.asymmetric;
        ms += a.ms;
    }
};
} // namespace ventilation
