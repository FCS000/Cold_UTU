#include "LumpedThermalModel.h"
#include <algorithm>

// Physical model: lumped first-order RC thermal network
//
//   C(fill) * dT/dt = Q_in - Q_cool
//
// where:
//   C(fill) = baseThermalCapacitance * (0.3 + 0.7 * fillLevel)
//             Empty room (fill=0): 30% of full mass (air only + structure)
//             Full room (fill=1):  100% (air + 10 tonnes of goods)
//
//   Q_in = (T_ambient - T) / R_wall + Q_door(t) + Q_latent
//   Q_cool = coolerPower * coolerEffectiveness * [thermostat]

LumpedThermalModel::LumpedThermalModel()
    : ambientTemperature_(25.0),
      baseThermalCapacitance_(300000.0), // J/C at 100% fill (air + ~10 t goods)
      fillLevel_(0.8),                   // 80% loaded by default
      thermalResistance_(0.05),          // C/W (well-insulated panels)
      coolerPower_(500.0),               // W
      doorHeatLoad_(0.0),
      latentHeatLoad_(0.0),
      coolerEffectiveness_(1.0),
      thermostatActive_(true),
      coolerRunning_(true),
      powerOn_(true),
      setpoint_(5.0),
      hysteresis_(1.0),
      doorOpenSteps_(0)
{}

void LumpedThermalModel::setFillLevel(double fillLevel) {
    fillLevel_ = std::clamp(fillLevel, 0.0, 1.0);
}

void LumpedThermalModel::setCoolerDegradation(double degradation) {
    // degradation in [0,1]; 0 = no effect, 1 = full failure
    // Only apply if thermostat is not already overridden by CoolerOff
    if (thermostatActive_) {
        coolerEffectiveness_ = std::clamp(1.0 - degradation, 0.0, 1.0);
    }
}

void LumpedThermalModel::applyEvent(EventType event)
{
    switch (event) {
    case EventType::DoorOpen:
        doorHeatLoad_ = 900.0;   // warm ambient air infiltration ~900 W
        doorOpenSteps_ = 0;
        break;

    case EventType::DoorClose:
        doorHeatLoad_  = 0.0;
        latentHeatLoad_ = 0.0;  // condensation stops
        doorOpenSteps_  = 0;
        break;

    case EventType::CoolerOff:
        coolerEffectiveness_ = 0.0;
        thermostatActive_    = false;
        coolerRunning_       = false;
        break;

    case EventType::CoolerOn:
        coolerEffectiveness_ = 1.0;
        thermostatActive_    = true;
        coolerRunning_       = true;
        break;

    case EventType::CoolerDegrading:
        // Degradation applied continuously via setCoolerDegradation()
        // This event just marks the start; thermostat stays active
        thermostatActive_ = true;
        coolerRunning_    = true;
        break;

    case EventType::HumiditySpike:
        // Latent heat from moisture condensation:
        //   Q_latent = m_dot * h_fg
        //   Assume ~0.01 kg/s moisture ingress, h_fg = 2501 kJ/kg
        //   Q_latent ≈ 25 W (conservative; full condensation is much higher)
        //   We use 80 W as a moderate realistic value for a cold room ingress
        latentHeatLoad_ = 80.0;
        if (doorHeatLoad_ < 50.0)
            doorHeatLoad_ = 50.0;
        break;

    case EventType::PowerOutage:
        powerOn_             = false;
        coolerEffectiveness_ = 0.0;
        thermostatActive_    = false;
        coolerRunning_       = false;
        break;

    case EventType::PowerRestored:
        powerOn_             = true;
        coolerEffectiveness_ = 1.0;
        thermostatActive_    = true;
        coolerRunning_       = true;
        latentHeatLoad_      = 0.0;
        break;

    case EventType::Impact:
        // Physical shock does not directly change temperature but is logged
        // No thermal effect modeled here (handled by AlarmEngine)
        break;

    case EventType::None:
    default:
        break;
    }
}

double LumpedThermalModel::computeDerivative(double currentTemperature)
{
    // Effective thermal capacitance depends on fill level
    // Empty room is much lighter -> heats/cools faster
    double C = baseThermalCapacitance_ * (0.3 + 0.7 * fillLevel_);

    // Heat into the room from ambient through walls
    double Q_envelope = (ambientTemperature_ - currentTemperature) / thermalResistance_;

    // Additional door + latent heat loads
    // Door load increases with time open (cold air spillout increases)
    if (doorHeatLoad_ > 0.0) {
        doorOpenSteps_++;
        // After 30 steps (~5 min), door load increases by 20% due to cold air spillout
        double spillFactor = 1.0 + std::min(0.2, doorOpenSteps_ * 0.007);
        Q_envelope += doorHeatLoad_ * spillFactor + latentHeatLoad_;
    }

    // Thermostat logic (only if power is on and thermostat is active)
    if (thermostatActive_ && powerOn_) {
        if (coolerRunning_ && currentTemperature < (setpoint_ - hysteresis_)) {
            coolerRunning_ = false;   // reached lower setpoint
        } else if (!coolerRunning_ && currentTemperature > (setpoint_ + hysteresis_)) {
            coolerRunning_ = true;    // temperature drifted above upper setpoint
        }
    }

    // Cooling power (zero if not running or power is off)
    double Q_cool = 0.0;
    if (coolerRunning_ && powerOn_) {
        Q_cool = coolerPower_ * coolerEffectiveness_;
    }

    return (Q_envelope - Q_cool) / C;
}
