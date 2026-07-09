#include "GridReconstruction.h"
#include <cmath>
#include <algorithm>

GridReconstructionEngine::GridReconstructionEngine()
    : grid_(GRID_SIZE, std::vector<double>(GRID_SIZE, 0.0)),
      maxIterations_(2000),
      convergenceTolerance_(1e-4),
      sorOmega_(1.7)  // SOR relaxation factor; 1.0=Gauss-Seidel, 1.5-1.9 optimal
{}

void GridReconstructionEngine::reconstruct(const ThermalMap& map)
{
    const int N = GRID_SIZE;
    const double tA = map.zoneTemps[0]; // top-left    (near door)
    const double tB = map.zoneTemps[1]; // top-right
    const double tC = map.zoneTemps[2]; // bottom-left (near cooler)
    const double tD = map.zoneTemps[3]; // bottom-right

    // ---- Set Dirichlet boundary conditions ----
    for (int j = 0; j < N; ++j) {
        double frac = static_cast<double>(j) / (N - 1);
        grid_[0][j]     = tA + (tB - tA) * frac;  // top edge
        grid_[N-1][j]   = tC + (tD - tC) * frac;  // bottom edge
    }
    for (int i = 0; i < N; ++i) {
        double frac = static_cast<double>(i) / (N - 1);
        grid_[i][0]     = tA + (tC - tA) * frac;  // left edge
        grid_[i][N-1]   = tB + (tD - tB) * frac;  // right edge
    }

    // ---- Initialize interior to mean boundary ----
    double meanBoundary = (tA + tB + tC + tD) / 4.0;
    for (int i = 1; i < N-1; ++i)
        for (int j = 1; j < N-1; ++j)
            grid_[i][j] = meanBoundary;

    // ---- SOR (Successive Over-Relaxation) solver ----
    // Solves the discrete Laplace equation:  T[i][j] = 0.25*(T neighbors)
    //
    // SOR update:
    //   T_gs   = 0.25*(T[i-1][j] + T[i+1][j] + T[i][j-1] + T[i][j+1])
    //   T_new  = T_old + omega * (T_gs - T_old)
    //
    // With omega=1 this is Gauss-Seidel (uses updated values in-place).
    // With omega in [1.5, 1.9] convergence is 5-10x faster than Jacobi.
    //
    // Unlike Jacobi, Gauss-Seidel updates are in-place on a single grid,
    // so no second buffer is needed and memory use is halved.

    for (int iter = 0; iter < maxIterations_; ++iter) {
        double maxDelta = 0.0;

        for (int i = 1; i < N-1; ++i) {
            for (int j = 1; j < N-1; ++j) {
                // Gauss-Seidel: uses already-updated neighbors (i-1,j) and (i,j-1)
                double gsVal = 0.25 * (grid_[i-1][j] + grid_[i+1][j] +
                                        grid_[i][j-1] + grid_[i][j+1]);
                double delta = sorOmega_ * (gsVal - grid_[i][j]);
                maxDelta     = std::max(maxDelta, std::fabs(delta));
                grid_[i][j] += delta;
            }
        }

        if (maxDelta < convergenceTolerance_) {
            break; // converged
        }
    }
}

double GridReconstructionEngine::averageTemperature() const
{
    double sum = 0.0;
    int count  = 0;
    for (const auto& row : grid_) {
        for (double v : row) {
            sum += v;
            ++count;
        }
    }
    return count > 0 ? sum / count : 0.0;
}

double GridReconstructionEngine::maxDeviationFromAverage() const
{
    double avg    = averageTemperature();
    double maxDev = 0.0;
    for (const auto& row : grid_) {
        for (double v : row) {
            maxDev = std::max(maxDev, std::fabs(v - avg));
        }
    }
    return maxDev;
}
