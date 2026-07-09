#include "IoTSimulator.h"
#include <cmath>

IoTSimulator::IoTSimulator(unsigned int seed)
    : rng_(seed),
      tempNoise_(0.0, 0.05),
      humidityNoise_(0.0, 0.5),
      impactDist_(0.0, 1.0),
      doorOpen_(false),
      coolerActive_(true),
      powerOn_(true),
      sensorDrift_(0.0),
      coolerDegrade_(0.0),
      wasDoorOpen_(false),
      wasCoolerActive_(true),
      wasPowerOn_(true),
      wasCoolerDegrading_(false),
      humidityState_(50.0)
{}

SensorReading IoTSimulator::nextReading(long long step, double currentTemp, double currentHumidity)
{
    SensorReading r{};
    r.event = EventType::None;
    r.sensorDropout = false;
    r.impactG = 0.0;

    // Save previous state
    wasDoorOpen_       = doorOpen_;
    wasCoolerActive_   = coolerActive_;
    wasPowerOn_        = powerOn_;
    bool wasDegrading  = (coolerDegrade_ > 0.0 && coolerDegrade_ < 1.0);

    // ---- Scripted scenario timeline ----
    // 0-99    : normal operation
    // 100-160 : door opened for restocking
    // 161-299 : door closed, normal
    // 300-450 : cooler failure
    // 451-549 : cooler restored
    // 500-580 : CoolerDegrading scenario (gradual degradation, not abrupt)
    // 550-570 : Impact/vibration events (transport shock)
    // 600-680 : humidity spike
    // 700-760 : power outage scenario

    // Door state
    doorOpen_ = (step >= 100 && step < 160);

    // Cooler abrupt failure (steps 300-450)
    if (step >= 300 && step < 450) {
        coolerActive_  = false;
        coolerDegrade_ = 0.0; // abrupt, not gradual
    } else if (step >= 450 && step < 500) {
        coolerActive_  = true;
        coolerDegrade_ = 0.0;
    } else if (step >= 500 && step < 580) {
        // Gradual degradation: cooler effectiveness goes from 1.0 -> 0.3
        coolerActive_  = true;
        coolerDegrade_ = (step - 500.0) / 80.0 * 0.7; // 0.0 -> 0.7 degradation
    } else if (step >= 580 && step < 650) {
        coolerActive_  = true;
        coolerDegrade_ = 0.0; // restored
    } else {
        coolerActive_  = true;
        coolerDegrade_ = 0.0;
    }

    // Power outage (steps 700-760)
    powerOn_ = !(step >= 700 && step < 760);

    // ---- Sensor drift: slowly increasing calibration error ----
    // After step 200, drift accumulates at 0.001 C/step
    if (step > 200) {
        sensorDrift_ += 0.001;
    }

    // ---- Determine discrete events (edge-triggered) ----
    bool humiditySpikeActive = (step >= 600 && step < 680);
    bool coolerDegrading     = (coolerDegrade_ > 0.0 && coolerDegrade_ < 1.0);
    bool impactEvent         = (step >= 550 && step < 570 && (step % 5 == 0));

    if (!powerOn_ && wasPowerOn_) {
        r.event = EventType::PowerOutage;
    } else if (powerOn_ && !wasPowerOn_) {
        r.event = EventType::PowerRestored;
    } else if (doorOpen_ && !wasDoorOpen_) {
        r.event = EventType::DoorOpen;
    } else if (!doorOpen_ && wasDoorOpen_) {
        r.event = EventType::DoorClose;
    } else if (!coolerActive_ && wasCoolerActive_) {
        r.event = EventType::CoolerOff;
    } else if (coolerActive_ && !wasCoolerActive_ && coolerDegrade_ == 0.0) {
        r.event = EventType::CoolerOn;
    } else if (coolerDegrading && !wasDegrading) {
        r.event = EventType::CoolerDegrading;
    } else if (humiditySpikeActive && step == 600) {
        r.event = EventType::HumiditySpike;
    } else if (impactEvent) {
        r.event = EventType::Impact;
    }

    // ---- Power outage: sensors report dropout (NaN-like: use sentinel -999) ----
    if (!powerOn_) {
        r.sensorDropout  = true;
        r.temperature    = -999.0;  // sentinel for dropout
        r.humidity       = -999.0;
        r.doorOpen       = doorOpen_;
        r.coolerActive   = false;
        r.powerOn        = false;
        r.impactG        = 0.0;
        return r;
    }

    // ---- Temperature reading with drift and noise ----
    r.temperature = currentTemp + sensorDrift_ + tempNoise_(rng_);

    // ---- Humidity: first-order lag + spike overlay ----
    double humiditySpikeLevel = humiditySpikeActive ? 15.0 : 0.0;
    double humidityTarget     = 50.0 + humiditySpikeLevel;
    constexpr double alpha    = 0.05;
    humidityState_            = humidityState_ + alpha * (humidityTarget - humidityState_);
    r.humidity                = humidityState_ + humidityNoise_(rng_);

    // ---- Impact reading ----
    if (impactEvent) {
        // Simulate an impact between 1g and 8g
        r.impactG = 1.0 + impactDist_(rng_) * 7.0;
    }

    r.doorOpen      = doorOpen_;
    r.coolerActive  = coolerActive_;
    r.powerOn       = true;

    // Pass degradation level via a custom field (used by EventEngine)
    // We encode it in impactG when not an impact event
    if (!impactEvent && coolerDegrading) {
        r.impactG = -(coolerDegrade_); // negative = degradation signal (convention)
    }

    return r;
}
