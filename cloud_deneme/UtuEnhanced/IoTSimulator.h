#pragma once
#include "Types.h"
#include <random>

class IoTSimulator {
public:
    explicit IoTSimulator(unsigned int seed);

    SensorReading nextReading(long long step, double currentTemp, double currentHumidity);

private:
    std::mt19937                          rng_;
    std::normal_distribution<double>      tempNoise_;
    std::normal_distribution<double>      humidityNoise_;
    std::uniform_real_distribution<double> impactDist_;

    bool   doorOpen_;
    bool   coolerActive_;
    bool   powerOn_;
    double sensorDrift_;      // cumulative calibration drift [C]
    double coolerDegrade_;    // current degradation level (0=none, 1=full fail)

    bool wasDoorOpen_;
    bool wasCoolerActive_;
    bool wasPowerOn_;
    bool wasCoolerDegrading_;

    double humidityState_;    // internal humidity state for first-order lag
};
