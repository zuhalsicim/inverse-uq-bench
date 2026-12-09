#pragma once

#include <cstddef>
#include <vector>

namespace inverse_uq {

struct Fem2DResult {
  std::size_t grid_n;
  double h;
  std::size_t num_dofs;
  std::size_t cg_iterations;
  double cg_residual;
  double l2_error;
  double h1_seminorm_error;
  std::vector<double> u;  // (n + 1) * (n + 1) row-major nodal solution
};

struct ConvergenceRow {
  std::size_t grid_n;
  double h;
  double l2_error;
  double h1_seminorm_error;
  double l2_rate;
  double h1_rate;
  std::size_t cg_iterations;
};

/**
 * Solves -div(kappa * grad(u)) + reaction * u = f on [0, 1]^2 with u = 0 on boundary
 * using P1 linear triangular finite elements and Jacobi-preconditioned Conjugate Gradient.
 * Uses the exact manufactured solution u*(x, y) = sin(pi * x) * sin(pi * y).
 */
Fem2DResult solve_fem_2d(std::size_t grid_n, double kappa = 1.0, double reaction = 0.0,
                         double tol = 1e-12, std::size_t max_iter = 20000);

/**
 * Runs an h-refinement study across the supplied mesh sizes and computes observed
 * L2 (expected ~2.0) and H1 seminorm (expected ~1.0) convergence rates.
 */
std::vector<ConvergenceRow> fem_convergence_study(const std::vector<std::size_t>& grid_sizes,
                                                  double kappa = 1.0, double reaction = 0.0);

}  // namespace inverse_uq
