#pragma once
#include <chrono>
#include <string>
#include <array>
#include <vector>

enum class EventType {
    None,
    DoorOpen,
    DoorClose,
    CoolerOn,
    CoolerOff,
    HumiditySpike,
    // --- NEW EVENTS ---
    Impact,             // Physical shock / vibration during transport
    CoolerDegrading,    // Gradual cooler effectiveness reduction
    PowerOutage,        // Full power loss (cooler + sensor dropout)
    PowerRestored       // Power restored after outage
};

struct SystemState {
    double temperature;   // average room temperature [C]
    double humidity;       // relative humidity [%]
    bool   doorOpen;
    bool   coolerActive;
    long long timestepIndex;
    // --- NEW ---
    bool   powerOn = true;
    double coolerEffectiveness = 1.0; // 1.0=full, degrades over time
    double impactG = 0.0;             // last impact acceleration [g]
};

struct SensorReading {
    double temperature;
    double humidity;
    bool doorOpen;
    bool coolerActive;
    EventType event;
    // --- NEW ---
    bool   powerOn = true;
    double impactG = 0.0;
    bool   sensorDropout = false; // true when reading is unreliable
};

// 4 logical zones in the cold storage room
constexpr int NUM_ZONES = 4;
constexpr int GRID_SIZE = 20; // 20x20 grid

struct ThermalMap {
    std::array<double, NUM_ZONES> zoneTemps;
};

enum class AlarmLevel { NORMAL, WARNING, CRITICAL };

struct IdealStateConfig {
    double tempMin = 2.0;
    double tempMax = 8.0;
    double humidityMin = 40.0;
    double humidityMax = 60.0;
    double hotspotDeviation = 3.0; // deg C deviation from mean considered a hotspot
    // --- MKT parameters ---
    double mktActivationEnergy = 83144.0; // J/mol (typical pharma: 83.144 kJ/mol)
    double mktWarningThreshold = 7.0;     // MKT > 7 C -> warning
    double mktCriticalThreshold = 9.0;    // MKT > 9 C -> critical
    // --- Predictive alarm ---
    double predictiveWindowSteps = 6;     // look ahead N steps
    double predictiveTempRateLimit = 0.1; // C/step rate that triggers warning
    // --- Exposure time ---
    int    exceedanceWarningSteps = 30;   // 5 min (at 10s/step)
    int    exceedanceCriticalSteps = 180; // 30 min
    // --- Impact ---
    double impactWarningG = 2.0;
    double impactCriticalG = 5.0;
};

// MKT history entry
struct TempRecord {
    double temperature;
    int    stepIndex;
};
