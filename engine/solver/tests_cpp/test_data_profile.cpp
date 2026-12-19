#include "simulation_data_profile.h"

#include <chrono>
#include <iostream>
#include <thread>

int main() {
    using namespace simulation::data_profile;
    TimingList timings;
    reset(false);
    { Timer timer(Phase::Other); }
    append(timings);
    if (!timings.empty()) return 1;
    reset(true);
    {
        Timer outer(Phase::Other);
        {
            Timer collect(Phase::Collect);
            {
                Timer convert(Phase::Convert);
                std::this_thread::sleep_for(std::chrono::milliseconds(2));
            }
        }
    }
    append(timings);
    if (timings.size() != names.size()) return 2;
    if (profile.current != nullptr) return 3;
    for (const auto& entry : timings)
        if (entry.durationMs < 0) return 4;
    if (profile.exclusiveMs[static_cast<std::size_t>(Phase::Convert)] <= 0) return 5;
    reset(false);
    timings.clear();
    append(timings);
    if (!timings.empty()) return 6;
    std::cout << "[OK] opt-in aggregate timings\n";
}
