#include "EventEngine.h"
#include <iostream>

bool EventEngine::process(EventType event, SystemState& state, LumpedThermalModel& model)
{
    if (event == EventType::None) {
        return false;
    }

    model.applyEvent(event);

    switch (event) {
        case EventType::DoorOpen:
            state.doorOpen = true;
            std::cout << "[EVENT] Door opened -> thermal load increased\n";
            break;
        case EventType::DoorClose:
            state.doorOpen = false;
            std::cout << "[EVENT] Door closed -> thermal load removed\n";
            break;
        case EventType::CoolerOff:
            state.coolerActive = false;
            std::cout << "[EVENT] Cooler failure -> cooling effect removed\n";
            break;
        case EventType::CoolerOn:
            state.coolerActive = true;
            std::cout << "[EVENT] Cooler restored -> cooling effect active\n";
            break;
        case EventType::HumiditySpike:
            std::cout << "[EVENT] Humidity spike detected -> latent heat load applied\n";
            break;
        case EventType::Impact:
            std::cout << "[EVENT] Impact/vibration detected -> product integrity check needed\n";
            break;
        case EventType::CoolerDegrading:
            std::cout << "[EVENT] Cooler degradation started -> effectiveness will decrease gradually\n";
            break;
        case EventType::PowerOutage:
            state.coolerActive = false;
            state.powerOn      = false;
            std::cout << "[EVENT] POWER OUTAGE -> cooler off, sensors unreliable\n";
            break;
        case EventType::PowerRestored:
            state.coolerActive = true;
            state.powerOn      = true;
            std::cout << "[EVENT] Power restored -> cooler restarting\n";
            break;
        default:
            break;
    }
    return true;
}
