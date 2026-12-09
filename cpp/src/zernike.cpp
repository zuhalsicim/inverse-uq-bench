#include "inverse_uq/zernike.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <vector>

namespace inverse_uq {

namespace {

// Solves dense symmetric positive-definite system A * dx = b via Gaussian elimination with
// partial pivoting (small systems: <= 17 unknowns).
bool solve_dense_linear(std::size_t n, std::vector<double> A, std::vector<double> b,
                        std::vector<double>& dx) {
  dx.assign(n, 0.0);
  for (std::size_t col = 0; col < n; ++col) {
    std::size_t pivot = col;
    double max_val = std::abs(A[col * n + col]);
    for (std::size_t row = col + 1; row < n; ++row) {
      const double v = std::abs(A[row * n + col]);
      if (v > max_val) {
        max_val = v;
        pivot = row;
      }
    }
    if (max_val < 1e-15) {
      return false;
    }
    if (pivot != col) {
      for (std::size_t k = col; k < n; ++k) {
        std::swap(A[col * n + k], A[pivot * n + k]);
      }
      std::swap(b[col], b[pivot]);
    }
    const double diag = A[col * n + col];
    for (std::size_t row = col + 1; row < n; ++row) {
      const double factor = A[row * n + col] / diag;
      A[row * n + col] = 0.0;
      for (std::size_t k = col + 1; k < n; ++k) {
        A[row * n + k] -= factor * A[col * n + k];
      }
      b[row] -= factor * b[col];
    }
  }
  for (std::size_t i = n; i-- > 0;) {
    double sum = b[i];
    for (std::size_t k = i + 1; k < n; ++k) {
      sum -= A[i * n + k] * dx[k];
    }
    dx[i] = sum / A[i * n + i];
  }
  return true;
}

}  // namespace

std::vector<double> eval_zernike_basis(const std::vector<double>& x, const std::vector<double>& y,
                                       std::size_t n_modes) {
  if (x.size() != y.size()) {
    throw std::invalid_argument("x and y must have identical lengths");
  }
  if (n_modes == 0 || n_modes > kMaxZernikeModes) {
    throw std::invalid_argument("n_modes must be between 1 and 15");
  }

  const std::size_t n = x.size();
  std::vector<double> out(n * n_modes, 0.0);

  const double s3 = std::sqrt(3.0);
  const double s5 = std::sqrt(5.0);
  const double s6 = std::sqrt(6.0);
  const double s8 = std::sqrt(8.0);
  const double s10 = std::sqrt(10.0);

  // Contiguous SIMD-friendly loop over pupil coordinates
  for (std::size_t i = 0; i < n; ++i) {
    const double xi = x[i];
    const double yi = y[i];
    const double r2 = xi * xi + yi * yi;
    const double r4 = r2 * r2;
    const double x2 = xi * xi;
    const double y2 = yi * yi;
    double* row = out.data() + i * n_modes;

    row[0] = 1.0;
    if (n_modes > 1) row[1] = 2.0 * xi;
    if (n_modes > 2) row[2] = 2.0 * yi;
    if (n_modes > 3) row[3] = s3 * (2.0 * r2 - 1.0);
    if (n_modes > 4) row[4] = s6 * (2.0 * xi * yi);
    if (n_modes > 5) row[5] = s6 * (x2 - y2);
    if (n_modes > 6) row[6] = s8 * (3.0 * r2 - 2.0) * yi;
    if (n_modes > 7) row[7] = s8 * (3.0 * r2 - 2.0) * xi;
    if (n_modes > 8) row[8] = s8 * (3.0 * x2 * yi - y2 * yi);
    if (n_modes > 9) row[9] = s8 * (x2 * xi - 3.0 * xi * y2);
    if (n_modes > 10) row[10] = s5 * (6.0 * r4 - 6.0 * r2 + 1.0);
    if (n_modes > 11) row[11] = s10 * (4.0 * r2 - 3.0) * (x2 - y2);
    if (n_modes > 12) row[12] = s10 * (4.0 * r2 - 3.0) * (2.0 * xi * yi);
    if (n_modes > 13) row[13] = s10 * (x2 * x2 - 6.0 * x2 * y2 + y2 * y2);
    if (n_modes > 14) row[14] = s10 * (4.0 * x2 * xi * yi - 4.0 * xi * y2 * yi);
  }
  return out;
}

std::vector<double> simulate_interferogram(const std::vector<double>& basis, std::size_t n_points,
                                           std::size_t n_modes, const std::vector<double>& coeffs,
                                           const std::vector<double>& phase_shifts,
                                           double irradiance, double visibility) {
  if (basis.size() != n_points * n_modes || coeffs.size() != n_modes) {
    throw std::invalid_argument("basis and coeffs dimensions must match n_points * n_modes");
  }
  const std::size_t n_frames = phase_shifts.size();
  std::vector<double> phase(n_points, 0.0);
  for (std::size_t i = 0; i < n_points; ++i) {
    const double* row = basis.data() + i * n_modes;
    double phi = 0.0;
    for (std::size_t j = 0; j < n_modes; ++j) {
      phi += row[j] * coeffs[j];
    }
    phase[i] = phi;
  }

  std::vector<double> intensity(n_frames * n_points, 0.0);
  for (std::size_t k = 0; k < n_frames; ++k) {
    const double dk = phase_shifts[k];
    double* frame = intensity.data() + k * n_points;
    for (std::size_t i = 0; i < n_points; ++i) {
      frame[i] = irradiance * (1.0 + visibility * std::cos(phase[i] + dk));
    }
  }
  return intensity;
}

ZernikeFitResult fit_zernike_lm(const std::vector<double>& basis, std::size_t n_points,
                                std::size_t n_modes, const std::vector<double>& measured,
                                const std::vector<double>& phase_shifts,
                                const std::vector<double>& initial_coeffs,
                                double initial_irradiance, double initial_visibility,
                                std::size_t max_iter, double tol) {
  const std::size_t n_frames = phase_shifts.size();
  if (basis.size() != n_points * n_modes || initial_coeffs.size() != n_modes ||
      measured.size() != n_frames * n_points) {
    throw std::invalid_argument("mismatched input dimensions for fit_zernike_lm");
  }

  // Parameters: [c_0..c_{M-1}, irradiance, visibility]
  const std::size_t p = n_modes + 2;
  std::vector<double> coeffs = initial_coeffs;
  double irr = initial_irradiance;
  double vis = initial_visibility;

  auto compute_sse = [&](const std::vector<double>& c_try, double a_try, double v_try) -> double {
    const auto pred =
        simulate_interferogram(basis, n_points, n_modes, c_try, phase_shifts, a_try, v_try);
    double sse = 0.0;
    for (std::size_t idx = 0; idx < pred.size(); ++idx) {
      const double diff = pred[idx] - measured[idx];
      sse += diff * diff;
    }
    return sse;
  };

  double sse = compute_sse(coeffs, irr, vis);
  double lambda = 1e-2;
  bool converged = false;
  std::size_t iter = 0;

  std::vector<double> phase(n_points, 0.0);
  std::vector<double> jtj(p * p, 0.0);
  std::vector<double> jtr(p, 0.0);
  std::vector<double> jac_row(p, 0.0);
  std::vector<double> step(p, 0.0);

  for (; iter < max_iter; ++iter) {
    for (std::size_t i = 0; i < n_points; ++i) {
      const double* row = basis.data() + i * n_modes;
      double phi = 0.0;
      for (std::size_t j = 0; j < n_modes; ++j) {
        phi += row[j] * coeffs[j];
      }
      phase[i] = phi;
    }

    std::fill(jtj.begin(), jtj.end(), 0.0);
    std::fill(jtr.begin(), jtr.end(), 0.0);

    for (std::size_t k = 0; k < n_frames; ++k) {
      const double dk = phase_shifts[k];
      const double* meas_frame = measured.data() + k * n_points;
      for (std::size_t i = 0; i < n_points; ++i) {
        const double angle = phase[i] + dk;
        const double c_ang = std::cos(angle);
        const double s_ang = std::sin(angle);
        const double pred = irr * (1.0 + vis * c_ang);
        const double res = pred - meas_frame[i];

        const double dphi = -irr * vis * s_ang;
        const double* b_row = basis.data() + i * n_modes;
        for (std::size_t j = 0; j < n_modes; ++j) {
          jac_row[j] = dphi * b_row[j];
        }
        jac_row[n_modes] = 1.0 + vis * c_ang;
        jac_row[n_modes + 1] = irr * c_ang;

        for (std::size_t r = 0; r < p; ++r) {
          const double jr = jac_row[r];
          jtr[r] += jr * res;
          for (std::size_t c = r; c < p; ++c) {
            jtj[r * p + c] += jr * jac_row[c];
          }
        }
      }
    }

    // Symmetrize and damp diagonal
    std::vector<double> damped = jtj;
    for (std::size_t r = 0; r < p; ++r) {
      for (std::size_t c = 0; c < r; ++c) {
        damped[r * p + c] = damped[c * p + r];
      }
      const double d = std::max(damped[r * p + r], 1e-8);
      damped[r * p + r] += lambda * d;
    }

    std::vector<double> neg_jtr(p);
    for (std::size_t r = 0; r < p; ++r) {
      neg_jtr[r] = -jtr[r];
    }

    if (!solve_dense_linear(p, damped, neg_jtr, step)) {
      lambda *= 10.0;
      continue;
    }

    double step_norm = 0.0;
    for (double s : step) step_norm += s * s;
    step_norm = std::sqrt(step_norm);

    std::vector<double> c_try = coeffs;
    for (std::size_t j = 0; j < n_modes; ++j) {
      c_try[j] += step[j];
    }
    const double a_try = std::max(1e-4, irr + step[n_modes]);
    const double v_try = std::clamp(vis + step[n_modes + 1], 1e-3, 1.0);
    const double sse_try = compute_sse(c_try, a_try, v_try);

    if (sse_try < sse) {
      const double rel_improv = (sse - sse_try) / std::max(sse, 1e-30);
      coeffs = std::move(c_try);
      irr = a_try;
      vis = v_try;
      sse = sse_try;
      lambda = std::max(lambda / 3.0, 1e-9);
      if (step_norm < tol || rel_improv < tol * 1e-2) {
        converged = true;
        ++iter;
        break;
      }
    } else {
      lambda = std::min(lambda * 5.0, 1e9);
      if (step_norm < tol) {
        converged = true;
        break;
      }
    }
  }

  return ZernikeFitResult{
      .coeffs = std::move(coeffs),
      .irradiance = irr,
      .visibility = vis,
      .rmse_intensity = std::sqrt(sse / static_cast<double>(measured.size())),
      .iterations = iter,
      .converged = converged,
  };
}

}  // namespace inverse_uq
