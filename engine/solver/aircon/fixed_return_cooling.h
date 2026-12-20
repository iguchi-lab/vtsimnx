#pragma once

#include "aircon/aircon_latent.h"
#include <algorithm>

namespace aircon::latent {

// The direct-return constraint and fixed-X PT trial use the same forward
// coil and discharge-at-load inversion. Keep sensible flow selection and
// temperature/latent output laws separate.
struct FixedReturnCoolingLaw {
    const VertexProperties& unit;
    double x, flow, conductance;

    LatentProcessResult loads(double room, double supply) const {
        AirconValidationData data{};
        data.indoorTemp = room;
        data.airconTemp = supply;
        data.indoorX = x;
        return estimateLatentProcess(data, OperationMode::Cooling,
            conductance * std::max(0., room-supply), flow, unit, true);
    }

    // Invert the monotone forward coil at a prescribed total heat rate.
    double discharge(double room, double watts) const {
        double lo = std::max(-80., room-watts/conductance), hi = room;
        for (int n = 0; n < 40; ++n) {
            const double mid = (lo+hi)*.5;
            if (totalHeatCapacity(loads(room,mid)) > watts) lo = mid;
            else hi = mid;
        }
        return hi;
    }

    bool feasible(double room, double supply, const LatentProcessResult& process,
                  double maximum, bool floorActive) const {
        return supply <= room && (unit.model != "RAC" || supply >= 5.) &&
            (!floorActive || process.coilTemp >= unit.min_coil_temperature) &&
            totalHeatCapacity(process) <= maximum;
    }
};

} // namespace aircon::latent
