#pragma once
#include "Types.h"
#include "LumpedThermalModel.h"
#include <iostream>

class EventEngine {
public:
    bool process(EventType event, SystemState& state, LumpedThermalModel& model);
};
