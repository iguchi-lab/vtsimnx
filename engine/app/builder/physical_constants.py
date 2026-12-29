"""Standard dry-air properties shared by builder assembly and validation.

Density roles (see engine/docs/constants_and_spec.md §2.2 / issue #163):
- DENSITY_DRY_AIR (1.2): volumetric-flow / advection convention (matches archenv::DENSITY_DRY_AIR)
- Temperature-dependent density for stack/psychrometrics lives in archenv.air_density (ideal gas)
"""
DENSITY_DRY_AIR = 1.2  # kg/m3, reference volumetric-flow convention
SPECIFIC_HEAT_AIR = 1006.0  # J/(kg K)
DRY_AIR_RHO_CP = DENSITY_DRY_AIR * SPECIFIC_HEAT_AIR


def dry_air_capacity(volume: float) -> float:
    """基準密度での空気熱容量 [J/K]。気積は m³。"""
    return DRY_AIR_RHO_CP * volume if volume > 0.0 else 0.0
