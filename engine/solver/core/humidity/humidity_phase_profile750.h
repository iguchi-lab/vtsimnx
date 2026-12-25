#pragma once
// Validation branch only. Durations are inclusive when phases are nested.
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdint>
#include <utility>
namespace hp750 {
enum Phase { Reduced, Rows, Implicit, Signature, Assemble, Compress, Analyze, Factor, Solve, Sensitivity, SensitivitySolve, Cooling, Count };
inline constexpr const char* names[] = {"ptx_reduced","ptx_water_rows","implicit_step","signature_rowmap","matrix_rhs_assembly","sparse_compress","pattern_analyze","numeric_factor","scalar_solve","water_response","sensitivity_solve","cooling_reduction"};
struct Totals {
    std::array<double, Count> ms{};
    std::array<std::uint64_t, Count> calls{};
    ~Totals() {
        for (int i=0;i<Count;++i) std::fprintf(stderr,"HUM750 %s %llu %.6f\n",names[i],static_cast<unsigned long long>(calls[i]),ms[i]);
    }
};
inline Totals totals;
struct Scope {
    using Clock=std::chrono::steady_clock;
    Phase p;
    Clock::time_point start=Clock::now();
    bool active=true;
    explicit Scope(Phase phase):p(phase){}
    void end() {
        if (!active) return;
        totals.ms[p]+=std::chrono::duration<double,std::milli>(Clock::now()-start).count();
        ++totals.calls[p]; active=false;
    }
    ~Scope(){end();}
};
template<class F> auto measure(Phase p,F&& f) -> decltype(f()) { Scope s(p); return f(); }
}
