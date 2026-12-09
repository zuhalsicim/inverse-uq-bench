#pragma once

#include <cstddef>
#include <vector>

namespace inverse_uq {

inline constexpr std::size_t kMaxZernikeModes = 15;

struct ZernikeFitResult {
  std::vector<double> coeffs;  // length n_modes (radians)
  double irradiance;
  double visibility;
  double rmse_intensity;
  std::size_t iterations;
  bool converged;
};

/**
 * Evaluates Noll-indexed orthonormal Zernike modes Z_1..Z_{n_modes} (n_modes <= 15)
 * at unit-disk pupil points (x[i], y[i]). Returns row-major matrix of shape (n_points, n_modes).
 */
std::vector<double> eval_zernike_basis(const std::vector<double>& x, const std::vector<double>& y,
                                       std::size_t n_modes = kMaxZernikeModes);

/**
 * Forward 3-step phase-shifting interferogram model:
 * I_{k,i} = irradiance * (1 + visibility * cos(sum_j coeffs[j] * Z_j(x_i, y_i) + phase_shifts[k]))
 * Returned flat as phase_shifts.size() * x.size().
 */
std::vector<double> simulate_interferogram(const std::vector<double>& basis, std::size_t n_points,
                                           std::size_t n_modes, const std::vector<double>& coeffs,
                                           const std::vector<double>& phase_shifts,
                                           double irradiance = 1.0, double visibility = 0.85);

/**
 * Reconstructs Zernike wavefront coefficients, mean irradiance, and fringe visibility from
 * noisy multi-frame interferograms using damped Levenberg-Marquardt nonlinear least squares
 * with exact analytical Jacobians.
 */
ZernikeFitResult fit_zernike_lm(const std::vector<double>& basis, std::size_t n_points,
                                std::size_t n_modes, const std::vector<double>& measured,
                                const std::vector<double>& phase_shifts,
                                const std::vector<double>& initial_coeffs,
                                double initial_irradiance = 1.0, double initial_visibility = 0.8,
                                std::size_t max_iter = 80, double tol = 1e-10);

}  // namespace inverse_uq
