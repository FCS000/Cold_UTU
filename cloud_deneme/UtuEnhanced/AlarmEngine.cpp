#include "AlarmEngine.h"
#include <algorithm>
#include <cmath>
#include <numeric>
#include <string>

// Universal gas constant [J/(mol*K)]
static constexpr double R_GAS = 8.314;

AlarmEngine::AlarmEngine(const IdealStateConfig& config) : config_(config) {}

// ---- Static MKT computation ----
// Mean Kinetic Temperature (ICH Q1A / WHO TRS 953 Annex 9):
//   MKT_K = -dH/R / ln( (1/n) * sum( exp(-dH / (R * T_i_K)) ) )
//   MKT_C = MKT_K - 273.15
double AlarmEngine::computeMKT(const std::deque<double>& tempHistC,
                                double activationEnergyJmol)
{
    if (tempHistC.empty()) return 0.0;

    double dHR  = activationEnergyJmol / R_GAS; // [K]
    double sumExp = 0.0;
    for (double tc : tempHistC) {
        double tk = tc + 273.15;
        sumExp += std::exp(-dHR / tk);
    }
    double avgExp = sumExp / static_cast<double>(tempHistC.size());
    if (avgExp <= 0.0) return 0.0;

    double mkt_K = -dHR / std::log(avgExp);
    return mkt_K - 273.15;
}

void AlarmEngine::acknowledge() {
    unacknowledgedAlarm_ = false;
    unacknowledgedSteps_ = 0;
}

void AlarmEngine::resetExceedance() {
    exceedanceSteps_ = 0;
    prevOutOfRange_  = false;
}

AlarmResult AlarmEngine::evaluate(const SystemState& state,
                                   double gridAverageTemp,
                                   double gridMaxDeviation,
                                   double impactG,
                                   bool   sensorDropout)
{
    AlarmResult result;
    result.level             = AlarmLevel::NORMAL;
    result.mkt               = 0.0;
    result.exceedanceSteps   = 0;
    result.predictiveAlert   = false;
    result.acknowledgeRequired = false;

    bool critical = false;
    bool warning  = false;

    // ---- Sensor dropout (power outage) ----
    if (sensorDropout) {
        critical = true;
        result.messages.push_back("CRITICAL: sensor dropout — power outage detected, no valid readings");
        result.level = AlarmLevel::CRITICAL;
        return result;
    }

    // ---- Update temperature history ----
    tempHistory_.push_back(state.temperature);
    if (static_cast<int>(tempHistory_.size()) > MKT_WINDOW)
        tempHistory_.pop_front();

    // ---- MKT calculation ----
    if (tempHistory_.size() >= 12) { // need at least 2 minutes of data
        double mkt = computeMKT(tempHistory_, config_.mktActivationEnergy);
        result.mkt = mkt;
        if (mkt > config_.mktCriticalThreshold) {
            critical = true;
            result.messages.push_back(
                "CRITICAL: MKT=" + std::to_string(mkt).substr(0,5) +
                " C exceeds GDP critical threshold (" +
                std::to_string(config_.mktCriticalThreshold).substr(0,4) + " C)"
                " — cumulative thermal exposure violation");
        } else if (mkt > config_.mktWarningThreshold) {
            warning = true;
            result.messages.push_back(
                "WARNING: MKT=" + std::to_string(mkt).substr(0,5) +
                " C above GDP warning threshold (" +
                std::to_string(config_.mktWarningThreshold).substr(0,4) + " C)");
        }
    }

    // ---- Predictive alarm: linear trend from last TREND_WINDOW steps ----
    if (static_cast<int>(tempHistory_.size()) >= TREND_WINDOW) {
        // Simple slope: (last - first) / window
        auto it = tempHistory_.end();
        double tLast  = *(--it);
        for (int k = 1; k < TREND_WINDOW; ++k) --it;
        double tFirst = *it;
        double rate   = (tLast - tFirst) / TREND_WINDOW; // C per step

        if (rate > config_.predictiveTempRateLimit) {
            // Project when temp will exceed upper limit
            double stepsToLimit = (config_.tempMax - state.temperature) / rate;
            if (stepsToLimit > 0 && stepsToLimit < config_.predictiveWindowSteps * 3) {
                result.predictiveAlert = true;
                warning = true;
                result.messages.push_back(
                    "PREDICTIVE: temperature rising at " +
                    std::to_string(rate * 6.0).substr(0,4) + " C/min — "
                    "will exceed " + std::to_string(config_.tempMax).substr(0,4) +
                    " C in ~" + std::to_string(static_cast<int>(stepsToLimit * 10 / 60)) +
                    " min if trend continues");
            }
        }
    }

    // ---- Exposure time: consecutive steps out of range ----
    bool outOfRange = (state.temperature < config_.tempMin ||
                       state.temperature > config_.tempMax);
    if (outOfRange) {
        exceedanceSteps_++;
    } else {
        exceedanceSteps_ = 0;
    }
    result.exceedanceSteps = exceedanceSteps_;

    if (exceedanceSteps_ >= config_.exceedanceCriticalSteps) {
        critical = true;
        result.messages.push_back(
            "CRITICAL: temperature out of range for " +
            std::to_string(exceedanceSteps_ * 10 / 60) +
            " min — GDP exceedance duration exceeded");
    } else if (exceedanceSteps_ >= config_.exceedanceWarningSteps) {
        warning = true;
        result.messages.push_back(
            "WARNING: temperature out of range for " +
            std::to_string(exceedanceSteps_ * 10 / 60) +
            " min (threshold: " +
            std::to_string(config_.exceedanceCriticalSteps * 10 / 60) + " min)");
    }

    // ---- Standard temperature check ----
    if (outOfRange) {
        double overshoot = std::max(config_.tempMin - state.temperature,
                                     state.temperature - config_.tempMax);
        if (overshoot > 2.0) {
            critical = true;
            result.messages.push_back(
                "CRITICAL: room temp " + std::to_string(state.temperature).substr(0,5) +
                " C far outside [" + std::to_string(config_.tempMin).substr(0,4) +
                ", " + std::to_string(config_.tempMax).substr(0,4) + "] C");
        } else {
            warning = true;
            result.messages.push_back(
                "WARNING: room temp " + std::to_string(state.temperature).substr(0,5) +
                " C outside [" + std::to_string(config_.tempMin).substr(0,4) +
                ", " + std::to_string(config_.tempMax).substr(0,4) + "] C");
        }
    }

    // ---- Humidity check ----
    if (state.humidity < config_.humidityMin || state.humidity > config_.humidityMax) {
        double overshoot = std::max(config_.humidityMin - state.humidity,
                                     state.humidity - config_.humidityMax);
        if (overshoot > 10.0) {
            critical = true;
            result.messages.push_back(
                "CRITICAL: humidity " + std::to_string(state.humidity).substr(0,5) +
                "% far outside [" + std::to_string(config_.humidityMin).substr(0,4) +
                ", " + std::to_string(config_.humidityMax).substr(0,4) + "]%");
        } else {
            warning = true;
            result.messages.push_back(
                "WARNING: humidity " + std::to_string(state.humidity).substr(0,5) +
                "% outside [" + std::to_string(config_.humidityMin).substr(0,4) +
                ", " + std::to_string(config_.humidityMax).substr(0,4) + "]%");
        }
    }

    // ---- Cooler failure ----
    if (!state.coolerActive) {
        warning = true;
        result.messages.push_back("WARNING: cooler unit is not active");
        if (state.temperature > config_.tempMax) {
            critical = true;
            result.messages.push_back("CRITICAL: cooler failure with temperature above setpoint");
        }
    } else if (state.coolerEffectiveness < 0.7 && state.coolerEffectiveness > 0.0) {
        warning = true;
        result.messages.push_back(
            "WARNING: cooler degraded to " +
            std::to_string(static_cast<int>(state.coolerEffectiveness * 100)) +
            "% effectiveness — maintenance required");
    }

    // ---- Localized hotspot detection ----
    if (gridMaxDeviation > config_.hotspotDeviation) {
        if (gridMaxDeviation > 2.0 * config_.hotspotDeviation) {
            critical = true;
            result.messages.push_back(
                "CRITICAL: hotspot maxDev=" + std::to_string(gridMaxDeviation).substr(0,4) +
                " C from grid avg=" + std::to_string(gridAverageTemp).substr(0,5) + " C");
        } else {
            warning = true;
            result.messages.push_back(
                "WARNING: hotspot maxDev=" + std::to_string(gridMaxDeviation).substr(0,4) +
                " C from grid avg=" + std::to_string(gridAverageTemp).substr(0,5) + " C");
        }
    }

    // ---- Impact alarm ----
    if (impactG >= config_.impactCriticalG) {
        critical = true;
        result.messages.push_back(
            "CRITICAL: impact detected " + std::to_string(impactG).substr(0,4) +
            " g — product integrity at risk");
    } else if (impactG >= config_.impactWarningG) {
        warning = true;
        result.messages.push_back(
            "WARNING: impact detected " + std::to_string(impactG).substr(0,4) +
            " g — check product packaging");
    }

    // ---- Acknowledge tracking ----
    bool alarmActive = (critical || warning);
    if (alarmActive && !unacknowledgedAlarm_) {
        unacknowledgedAlarm_ = true;
        unacknowledgedSteps_ = 0;
    } else if (alarmActive && unacknowledgedAlarm_) {
        unacknowledgedSteps_++;
        if (unacknowledgedSteps_ >= ESCALATION_STEPS) {
            critical = true; // escalate unacknowledged alarm to critical
            result.acknowledgeRequired = true;
            result.messages.push_back(
                "CRITICAL ESCALATION: alarm unacknowledged for " +
                std::to_string(unacknowledgedSteps_ * 10 / 60) +
                " min — immediate operator response required");
        }
    } else if (!alarmActive) {
        unacknowledgedAlarm_  = false;
        unacknowledgedSteps_  = 0;
    }

    // ---- Set final alarm level ----
    if (critical) {
        result.level = AlarmLevel::CRITICAL;
    } else if (warning) {
        result.level = AlarmLevel::WARNING;
    } else {
        result.level = AlarmLevel::NORMAL;
        result.messages.push_back("NORMAL: all parameters within ideal state configuration");
    }

    return result;
}
