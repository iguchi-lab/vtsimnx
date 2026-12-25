"""Validation-only phase timing. Never changes the production candidate."""
from pathlib import Path

root = Path("engine/solver/core/thermal")
header = root / "thermal_schur.h"
src = root / "thermal_solver_linear_direct.cpp"

def one(s, old, new):
    assert s.count(old) == 1, old
    return s.replace(old, new, 1)

s = header.read_text()
s = one(s, "#include <vector>", """#include <vector>
#include <chrono>
#include <cstdio>""")
s = one(s, "namespace ThermalSolverLinearDirect::detail {", """namespace ThermalSolverLinearDirect::detail {
enum ProfilePhase { Prep, Reduce, History, Expand, SchurSolve, Dense, Residual,
                    Direct, Heating, Cooling, Outlet, Neutral, Lift, Scratch, Fallback, PhaseCount };
struct Profile658 {
    unsigned long long count[PhaseCount]{};
    double ms[PhaseCount]{};
    ~Profile658() {
        const char* names[] = {"prepare","reduce","history","expand","schur_solve","dense","residual",
            "direct_total","heating","cooling","outlet","neutral","lift","scratch_sparse","normal_sparse"};
        for (int i = 0; i < PhaseCount; ++i)
            std::fprintf(stderr, "PROFILE658 %s count=%llu ms=%.3f\\n", names[i], count[i], ms[i]);
    }
};
inline Profile658 profile658;
struct ProfileScope {
    using Clock = std::chrono::steady_clock;
    ProfilePhase id;
    Clock::time_point start = Clock::now();
    bool done = false;
    explicit ProfileScope(ProfilePhase p) : id(p) {}
    void stop() {
        if (done) return;
        done = true;
        ++profile658.count[id];
        profile658.ms[id] += std::chrono::duration<double, std::milli>(Clock::now()-start).count();
    }
    ~ProfileScope() { stop(); }
};
""")
for signature, phase in [
    ("bool prepare(const System& s, IsWall eliminate) {", "Prep"),
    ("bool reduce(const System& s, Eigen::MatrixXd& small, Eigen::VectorXd& rhs) {", "Reduce"),
    ("bool expand(const Eigen::VectorXd& air, std::vector<double>& x) const {", "Expand"),
    ("bool solve(const System& s, std::vector<double>& x, double tolerance) {", "SchurSolve"),
]:
    s = one(s, signature, signature + "\n        ProfileScope profile(" + phase + ");")
s = one(s, "history_ = lu_.solve(d);", "ProfileScope history(History);\n            history_ = lu_.solve(d);")
s = one(s, "Eigen::FullPivLU<Eigen::MatrixXd> factor(small);", "ProfileScope dense(Dense);\n        Eigen::FullPivLU<Eigen::MatrixXd> factor(small);")
s = one(s, "const Eigen::VectorXd air = factor.solve(rhs);", "const Eigen::VectorXd air = factor.solve(rhs);\n        dense.stop();")
s = one(s, "double scale = 1., error = 0.;", "ProfileScope residualTimer(Residual);\n        double scale = 1., error = 0.;")
header.write_text(s)

s = src.read_text()
s = one(s, "#include <optional>", "#include <optional>\n#include <utility>")
for name, phase in [("solveHeatingConstraint","Heating"),("solveCoolingConstraint","Cooling"),
                    ("limitRacOutlets","Outlet"),("racNeutralTemperature","Neutral"),("heatingLiftResponse","Lift"),
                    ("solveTemperaturesLinearDirect","Direct")]:
    # Definition is the first occurrence; guard checks count and exact matched text.
    index = s.index(name+"(")
    pos = s.index("{",index)+1
    s = s[:pos] + f"\n    detail::ProfileScope phaseTimer(detail::{phase});" + s[pos:]
# Use an instrumented forwarding wrapper; timed only for four scratch calls.
needle = "namespace {\n"
s = s.replace(needle, needle + """
template<class... Args>
bool profileScratch(Args&&... args) {
    detail::ProfileScope p(detail::Scratch);
    return detail::solveSparseDirect(std::forward<Args>(args)...);
}
""", 1)
assert s.count("detail::solveSparseDirect(scratch,") == 4
s = s.replace("detail::solveSparseDirect(scratch,", "profileScratch(scratch,")
s = one(s, "solved = detail::solveSparseDirect(\n", "detail::ProfileScope fallbackTimer(detail::Fallback);\n        solved = detail::solveSparseDirect(\n")
src.write_text(s)
