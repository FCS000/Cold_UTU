#pragma once
#include "Types.h"
#include <vector>

class GridReconstructionEngine {
public:
    GridReconstructionEngine();

    // Solve Laplace equation on GRID_SIZE x GRID_SIZE grid using SOR
    // (Successive Over-Relaxation, omega=1.7 by default)
    void reconstruct(const ThermalMap& map);

    double averageTemperature()    const;
    double maxDeviationFromAverage() const;

    // For display / export
    const std::vector<std::vector<double>>& grid() const { return grid_; }

    // Tune SOR parameter (1.0=Gauss-Seidel, 1.5-1.9 for SOR)
    void setSORomega(double omega) { sorOmega_ = omega; }

private:
    std::vector<std::vector<double>> grid_;
    int    maxIterations_;
    double convergenceTolerance_;
    double sorOmega_;
};
