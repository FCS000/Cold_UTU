#pragma once
#include "Types.h"

// First-order lumped thermal model of the cold storage room.
// Physical analogy (RC thermal network):
//   C * dT/dt = Q_in - Q_cool
//
// Enhancements over baseline:
//   1. Thermal capacitance scales with fill level (occupancy ratio)
//   2. Latent heat load from humidity condensation (Q_latent = m_dot * h_fg)
//   3. Gradual cooler degradation (coolerEffectiveness_ ramps down)
//   4. Power outage: both cooler and thermostat disabled
class LumpedThermalModel {
public:
    LumpedThermalModel();

    // React to a discrete event. Updates internal thermal load / cooler state.
    void applyEvent(EventType event);

    // Set fill level [0.0 = empty, 1.0 = fully loaded].
    // Affects thermal capacitance (more goods = more thermal mass = slower response).
    void setFillLevel(double fillLevel);

    // Apply gradual cooler degradation [0=no degradation, 1=full failure]
    void setCoolerDegradation(double degradation);

    // Compute dT/dt given the current temperature.
    // Non-const because the thermostat may flip coolerRunning_.
    double computeDerivative(double currentTemperature);

    // Diagnostics
    double thermalLoad()         const { return totalHeatLoad_(); }
    double coolerEffectiveness() const { return coolerEffectiveness_; }
    bool   isCoolerRunning()     const { return coolerRunning_; }
    bool   isPowerOn()           const { return powerOn_; }

private:
    double totalHeatLoad_() const {
        return doorHeatLoad_ + latentHeatLoad_;
    }

    double ambientTemperature_;
    double baseThermalCapacitance_;  // J/C at 100% fill
    double fillLevel_;               // 0.0 - 1.0
    double thermalResistance_;
    double coolerPower_;
    double doorHeatLoad_;
    double latentHeatLoad_;          // from humidity condensation
    double coolerEffectiveness_;
    // Thermostat state
    bool   thermostatActive_;
    bool   coolerRunning_;
    bool   powerOn_;
    double setpoint_;
    double hysteresis_;
    int    doorOpenSteps_;           // counts steps door has been open
};
