#pragma once
#include "Types.h"
#include <vector>
#include <string>
#include <deque>

struct AlarmResult {
    AlarmLevel level;
    std::vector<std::string> messages;
    double mkt = 0.0;           // Mean Kinetic Temperature [C]
    int    exceedanceSteps = 0; // consecutive steps outside range
    bool   predictiveAlert = false;
    bool   acknowledgeRequired = false;
};

// Enhanced alarm engine with:
//   1. Mean Kinetic Temperature (MKT) — Arrhenius-based, FDA/GDP compliant
//   2. Predictive alarm — trend-based early warning (dT/dt)
//   3. Exposure time tracking — cumulative out-of-range duration
//   4. Impact alarm — physical shock detection
//   5. Acknowledge tracking — unacknowledged alarms escalate
class AlarmEngine {
public:
    explicit AlarmEngine(const IdealStateConfig& config);

    AlarmResult evaluate(const SystemState& state,
                          double gridAverageTemp,
                          double gridMaxDeviation,
                          double impactG = 0.0,
                          bool   sensorDropout = false);

    // Call when an alarm has been acknowledged by an operator
    void acknowledge();

    // Reset exposure counter (e.g. after alarm cleared)
    void resetExceedance();

    // Compute Mean Kinetic Temperature from temperature history
    // Uses Haynes equation: MKT = dH/R / ln( sum(exp(-dH/R/T_i)) / n )
    // T must be in Kelvin for the Arrhenius calculation
    static double computeMKT(const std::deque<double>& tempHistC,
                              double activationEnergyJmol);

private:
    IdealStateConfig config_;

    // Temperature history for MKT and trend calculation
    std::deque<double> tempHistory_;
    static constexpr int MKT_WINDOW = 360;      // 1 hour at 10s steps
    static constexpr int TREND_WINDOW = 6;      // 1 minute for dT/dt

    // Exposure tracking
    int  exceedanceSteps_      = 0;
    bool prevOutOfRange_       = false;

    // Acknowledge tracking
    bool unacknowledgedAlarm_  = false;
    int  unacknowledgedSteps_  = 0;
    static constexpr int ESCALATION_STEPS = 60; // 10 min before escalation
};
