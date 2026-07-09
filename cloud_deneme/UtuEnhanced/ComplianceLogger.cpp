#include "ComplianceLogger.h"
#include <iomanip>
#include <sstream>
#include <algorithm>
#include <iostream>

ComplianceLogger::ComplianceLogger(const std::string& csvPath)
    : csvPath_(csvPath)
{
    file_.open(csvPath);
    if (!file_.is_open()) return;

    // CSV header
    file_ << "step,sim_time_sec,temperature_C,humidity_pct,"
          << "door_open,cooler_active,power_on,cooler_effectiveness,"
          << "alarm_level,mkt_C,exceedance_steps,predictive_alert,"
          << "alarm_messages\n";
}

ComplianceLogger::~ComplianceLogger() {
    if (file_.is_open()) file_.close();
}

static std::string escapeCSV(const std::string& s) {
    // Wrap in quotes and escape internal quotes
    std::string out = "\"";
    for (char c : s) {
        if (c == '"') out += '"';
        out += c;
    }
    out += '"';
    return out;
}

static std::string alarmLevelStr(AlarmLevel lvl) {
    switch (lvl) {
        case AlarmLevel::NORMAL:   return "NORMAL";
        case AlarmLevel::WARNING:  return "WARNING";
        case AlarmLevel::CRITICAL: return "CRITICAL";
    }
    return "?";
}

void ComplianceLogger::log(long long step, double simTimeSec,
                            const SystemState& state,
                            const AlarmResult& alarm,
                            double mkt)
{
    if (!file_.is_open()) return;

    // Aggregate messages
    std::string msgs;
    for (const auto& m : alarm.messages) {
        if (!msgs.empty()) msgs += " | ";
        msgs += m;
    }

    file_ << step << ","
          << std::fixed << std::setprecision(1) << simTimeSec << ","
          << std::setprecision(4) << state.temperature << ","
          << state.humidity << ","
          << (state.doorOpen ? 1 : 0) << ","
          << (state.coolerActive ? 1 : 0) << ","
          << (state.powerOn ? 1 : 0) << ","
          << std::setprecision(3) << state.coolerEffectiveness << ","
          << alarmLevelStr(alarm.level) << ","
          << std::setprecision(4) << mkt << ","
          << alarm.exceedanceSteps << ","
          << (alarm.predictiveAlert ? 1 : 0) << ","
          << escapeCSV(msgs) << "\n";

    // Statistics
    if (alarm.level != AlarmLevel::NORMAL) {
        totalAlarmSteps_++;
        if (firstExceedanceStep_ < 0) firstExceedanceStep_ = step;
    }
    if (alarm.level == AlarmLevel::CRITICAL) totalCriticalSteps_++;
    maxTempSeen_ = std::max(maxTempSeen_, state.temperature);
    if (state.temperature > -900.0) // skip dropout sentinel
        minTempSeen_ = std::min(minTempSeen_, state.temperature);
}

void ComplianceLogger::writeSummary(long long totalSteps, double dtSec)
{
    if (!file_.is_open()) return;
    file_ << "\n# COMPLIANCE SUMMARY\n";
    file_ << "# Total steps," << totalSteps << "\n";
    file_ << "# Total sim time (min)," << std::fixed << std::setprecision(1)
          << totalSteps * dtSec / 60.0 << "\n";
    file_ << "# Alarm steps," << totalAlarmSteps_ << "\n";
    file_ << "# Critical steps," << totalCriticalSteps_ << "\n";
    file_ << "# Max temperature (C)," << std::setprecision(3) << maxTempSeen_ << "\n";
    file_ << "# Min temperature (C)," << minTempSeen_ << "\n";
    if (firstExceedanceStep_ >= 0)
        file_ << "# First exceedance at step," << firstExceedanceStep_
              << " (" << std::setprecision(1) << firstExceedanceStep_ * dtSec / 60.0 << " min)\n";
    file_.flush();
    std::cout << "\n[COMPLIANCE] Log written to: " << csvPath_ << "\n";
}
