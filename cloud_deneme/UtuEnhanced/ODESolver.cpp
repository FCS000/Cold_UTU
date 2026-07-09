#include "ODESolver.h"

ODESolver::ODESolver(Method method) : method_(method) {}

double ODESolver::step(double y, double dt, const std::function<double(double)>& derivative) const {
    switch (method_) {
        case Method::Euler: return stepEuler(y, dt, derivative);
        case Method::RK4:   return stepRK4(y, dt, derivative);
    }
    return y;
}

double ODESolver::stepEuler(double y, double dt, const std::function<double(double)>& derivative) const {
    double k1 = derivative(y);
    return y + dt * k1;
}

double ODESolver::stepRK4(double y, double dt, const std::function<double(double)>& derivative) const {
    double k1 = derivative(y);
    double k2 = derivative(y + 0.5 * dt * k1);
    double k3 = derivative(y + 0.5 * dt * k2);
    double k4 = derivative(y + dt * k3);
    return y + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
}
