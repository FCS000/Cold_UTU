#pragma once
#include "Types.h"

// Zone layout (top-down view):
//
//   +----------+----------+----------+
//   | Zone A   | Zone B   | Zone E   |  <- A near door, E far corner (dead zone)
//   | (door)   |          | (corner) |
//   +----------+----------+----------+
//   | Zone C   | Zone D   | Zone F   |  <- C nearest cooler
//   | (cooler) |          | (corner) |
//   +----------+----------+----------+
//
// Zones E and F are "dead zones" — areas with poor air circulation
// where cold air from the cooler does not reach effectively.
// The grid reconstruction uses only A-D as boundary constraints.

constexpr int NUM_ZONES_EXTENDED = 6;

struct ExtendedThermalMap {
    std::array<double, NUM_ZONES_EXTENDED> zoneTemps;
    // zoneTemps[0]=A, [1]=B, [2]=C, [3]=D, [4]=E(dead), [5]=F(dead)
};

class MapGenerator {
public:
    MapGenerator();

    // Returns a ThermalMap (4 zones) for the grid reconstruction
    ThermalMap generate(const SystemState& state) const;

    // Returns extended map with dead zones for reporting
    ExtendedThermalMap generateExtended(const SystemState& state) const;

private:
    // Cooler distances from each zone (normalised, zone C = 1.0 reference)
    static constexpr double DIST_A = 2.5; // far from cooler
    static constexpr double DIST_B = 2.0;
    static constexpr double DIST_C = 1.0; // reference (closest)
    static constexpr double DIST_D = 1.4;
    static constexpr double DIST_E = 3.5; // dead zone corner
    static constexpr double DIST_F = 3.0; // dead zone corner

    double coolerEffect(double distance, double effectiveness) const;
};
