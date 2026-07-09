#include "MapGenerator.h"
#include <cmath>
#include <algorithm>

MapGenerator::MapGenerator() {}

// Cooler effect scales with 1/r^2 (inverse square law for heat flux)
// At reference distance (Zone C), effect = coolerPower [arbitrary units]
// At greater distances, effect falls off proportionally.
double MapGenerator::coolerEffect(double distance, double effectiveness) const {
    // Maximum cooling offset at reference zone C (distance=1.0) = -2.0 C
    constexpr double MAX_COOL_OFFSET = -2.0;
    return MAX_COOL_OFFSET * effectiveness / (distance * distance);
}

ThermalMap MapGenerator::generate(const SystemState& state) const
{
    ThermalMap map{};
    double base        = state.temperature;
    double eff         = state.coolerEffectiveness;  // 0.0-1.0
    bool   doorOpen    = state.doorOpen;
    bool   coolerOn    = state.coolerActive;

    // Cooler effectiveness: zero if cooler is off
    double actualEff = coolerOn ? eff : 0.0;

    // ---- Zone A: near the door ----
    // Direct warm air infiltration when door opens; also slight cooler distance penalty
    double doorInfluenceA = doorOpen ? 2.5 : 0.1;
    map.zoneTemps[0] = base + doorInfluenceA + coolerEffect(DIST_A, actualEff);

    // ---- Zone B: top-right, away from door and cooler ----
    // Door heat diffuses here with a lag (about 40% of door effect)
    double doorInfluenceB = doorOpen ? 1.0 : 0.2;
    map.zoneTemps[1] = base + doorInfluenceB + coolerEffect(DIST_B, actualEff);

    // ---- Zone C: nearest to cooler unit ----
    // Strongest cooling; when cooler fails, this zone warms fastest
    double failPenaltyC = coolerOn ? 0.0 : 1.5;
    map.zoneTemps[2] = base + failPenaltyC + coolerEffect(DIST_C, actualEff);

    // ---- Zone D: intermediate ----
    double doorInfluenceD = doorOpen ? 0.4 : 0.0;
    double failPenaltyD   = coolerOn ? 0.0 : 0.8;
    map.zoneTemps[3] = base + doorInfluenceD + failPenaltyD + coolerEffect(DIST_D, actualEff);

    return map;
}

ExtendedThermalMap MapGenerator::generateExtended(const SystemState& state) const
{
    ExtendedThermalMap ext{};
    ThermalMap base4 = generate(state);

    // Copy the 4 standard zones
    for (int i = 0; i < NUM_ZONES; ++i)
        ext.zoneTemps[i] = base4.zoneTemps[i];

    double base    = state.temperature;
    double eff     = state.coolerEffectiveness;
    bool   coolerOn = state.coolerActive;
    double actualEff = coolerOn ? eff : 0.0;

    // ---- Zone E: far corner (dead zone, top-right area) ----
    // Poor air circulation: cooler effect minimal, door heat accumulates
    // Temperature tends to be 1-2 C warmer than Zone B
    double doorInfluenceE = state.doorOpen ? 1.5 : 0.6;
    ext.zoneTemps[4] = base + doorInfluenceE + coolerEffect(DIST_E, actualEff) + 0.8;
    //                                                                             ^-- stagnant air penalty

    // ---- Zone F: far corner (dead zone, bottom-right area) ----
    double failPenaltyF = coolerOn ? 0.0 : 1.0;
    ext.zoneTemps[5] = base + failPenaltyF + coolerEffect(DIST_F, actualEff) + 0.5;

    return ext;
}
