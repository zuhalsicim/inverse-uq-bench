#include <gtest/gtest.h>

#include <cmath>
#include <cstddef>
#include <numbers>
#include <random>
#include <vector>

#include "inverse_uq/fem2d.hpp"
#include "inverse_uq/zernike.hpp"

namespace {

TEST(Fem2DTest, ConvergenceOrdersMatchP1Theory) {
  const auto rows = inverse_uq::fem_convergence_study({8, 16, 32, 64}, 1.0, 2.5);
  ASSERT_EQ(rows.size(), 4U);
  // Finest mesh refinement rate must match O(h^2) in L2 and O(h) in H1 seminorm
  EXPECT_GT(rows.back().l2_rate, 1.95);
  EXPECT_LT(rows.back().l2_rate, 2.08);
  EXPECT_GT(rows.back().h1_rate, 0.97);
  EXPECT_LT(rows.back().h1_rate, 1.05);
  EXPECT_LT(rows.back().l2_error, 1e-3);
}

TEST(ZernikeTest, BasisOrthonormalityOnUnitDisk) {
  std::vector<double> x;
  std::vector<double> y;
  constexpr int kGrid = 120;
  const double step = 2.0 / static_cast<double>(kGrid);
  for (int iy = 0; iy < kGrid; ++iy) {
    const double yy = -1.0 + (static_cast<double>(iy) + 0.5) * step;
    for (int ix = 0; ix < kGrid; ++ix) {
      const double xx = -1.0 + (static_cast<double>(ix) + 0.5) * step;
      if (xx * xx + yy * yy <= 1.0) {
        x.push_back(xx);
        y.push_back(yy);
      }
    }
  }

  constexpr std::size_t kModes = 11;
  const auto basis = inverse_uq::eval_zernike_basis(x, y, kModes);
  const double area_weight = (step * step) / std::numbers::pi;

  for (std::size_t a = 0; a < kModes; ++a) {
    for (std::size_t b = 0; b < kModes; ++b) {
      double integral = 0.0;
      for (std::size_t i = 0; i < x.size(); ++i) {
        integral += basis[i * kModes + a] * basis[i * kModes + b] * area_weight;
      }
      const double expected = (a == b) ? 1.0 : 0.0;
      EXPECT_NEAR(integral, expected, 2.5e-2);
    }
  }
}

TEST(ZernikeTest, LevenbergMarquardtRecoversNoisyWavefront) {
  std::vector<double> x;
  std::vector<double> y;
  constexpr int kGrid = 24;
  for (int iy = 0; iy < kGrid; ++iy) {
    const double yy = -0.95 + 1.90 * static_cast<double>(iy) / static_cast<double>(kGrid - 1);
    for (int ix = 0; ix < kGrid; ++ix) {
      const double xx = -0.95 + 1.90 * static_cast<double>(ix) / static_cast<double>(kGrid - 1);
      if (xx * xx + yy * yy <= 0.96) {
        x.push_back(xx);
        y.push_back(yy);
      }
    }
  }

  constexpr std::size_t kModes = 8;
  const auto basis = inverse_uq::eval_zernike_basis(x, y, kModes);
  const std::vector<double> true_c = {0.15, -0.30, 0.25, 0.45, -0.20, 0.35, -0.18, 0.22};
  const std::vector<double> shifts = {0.0, 0.5 * std::numbers::pi, std::numbers::pi};
  auto meas =
      inverse_uq::simulate_interferogram(basis, x.size(), kModes, true_c, shifts, 1.2, 0.85);

  std::mt19937 rng(42);
  std::normal_distribution<double> noise(0.0, 0.01);
  for (double& v : meas) {
    v += noise(rng);
  }

  std::vector<double> init_c(kModes, 0.0);
  const auto fit =
      inverse_uq::fit_zernike_lm(basis, x.size(), kModes, meas, shifts, init_c, 1.0, 0.7);
  ASSERT_TRUE(fit.converged);
  EXPECT_NEAR(fit.irradiance, 1.2, 1.5e-2);
  EXPECT_NEAR(fit.visibility, 0.85, 1.5e-2);
  for (std::size_t j = 0; j < kModes; ++j) {
    EXPECT_NEAR(fit.coeffs[j], true_c[j], 1.5e-2);
  }
}

}  // namespace
