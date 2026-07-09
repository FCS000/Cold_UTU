#pragma once
#include "Types.h"
#include "AlarmEngine.h"
#include <fstream>
#include <string>
#include <vector>

// GDP/GMP compliance logger: records every out-of-range event and
// overall simulation statistics to a CSV file for audit trail purposes.
class ComplianceLogger {
public:
    explicit ComplianceLogger(const std::string& csvPath);
    ~ComplianceLogger();

    // Log one simulation step
    void log(long long step, double simTimeSec,
             const SystemState& state,
             const AlarmResult& alarm,
             double mkt);

    // Write summary at simulation end
    void writeSummary(long long totalSteps, double dtSec);

private:
    std::ofstream file_;
    std::string   csvPath_;

    // Statistics
    int    totalAlarmSteps_    = 0;
    int    totalCriticalSteps_ = 0;
    double maxTempSeen_        = -999.0;
    double minTempSeen_        =  999.0;
    long long firstExceedanceStep_ = -1;
};
