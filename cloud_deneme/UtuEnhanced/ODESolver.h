#pragma once
#include <functional>

class ODESolver {
public:
    enum class Method { Euler, RK4 };
    explicit ODESolver(Method method = Method::RK4);
    double step(double y, double dt, const std::function<double(double)>& derivative) const;
private:
    Method method_;
    double stepEuler(double y, double dt, const std::function<double(double)>& derivative) const;
    double stepRK4(double y, double dt, const std::function<double(double)>& derivative) const;
};
