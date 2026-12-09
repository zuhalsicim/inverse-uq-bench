#include "inverse_uq/fem2d.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <numbers>
#include <stdexcept>
#include <utility>
#include <vector>

namespace inverse_uq {

namespace {

constexpr double kPi = std::numbers::pi;

inline double exact_u(double x, double y) {
  return std::sin(kPi * x) * std::sin(kPi * y);
}

inline std::pair<double, double> exact_grad(double x, double y) {
  return {
      kPi * std::cos(kPi * x) * std::sin(kPi * y),
      kPi * std::sin(kPi * x) * std::cos(kPi * y),
  };
}

inline double rhs_f(double x, double y, double kappa, double reaction) {
  return (2.0 * kPi * kPi * kappa + reaction) * exact_u(x, y);
}

struct CsrMatrix {
  std::size_t n = 0;
  std::vector<std::size_t> row_ptr;
  std::vector<std::size_t> col_idx;
  std::vector<double> values;

  void matvec(const std::vector<double>& x, std::vector<double>& y) const {
    y.assign(n, 0.0);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (n >= 2048)
#endif
    for (std::ptrdiff_t row = 0; row < static_cast<std::ptrdiff_t>(n); ++row) {
      double acc = 0.0;
      const std::size_t r = static_cast<std::size_t>(row);
      const std::size_t start = row_ptr[r];
      const std::size_t end = row_ptr[r + 1];
      for (std::size_t idx = start; idx < end; ++idx) {
        acc += values[idx] * x[col_idx[idx]];
      }
      y[r] = acc;
    }
  }
};

double dot(const std::vector<double>& a, const std::vector<double>& b) {
  double acc = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    acc += a[i] * b[i];
  }
  return acc;
}

}  // namespace

Fem2DResult solve_fem_2d(std::size_t grid_n, double kappa, double reaction, double tol,
                         std::size_t max_iter) {
  if (grid_n < 2) {
    throw std::invalid_argument("grid_n must be at least 2");
  }
  if (kappa <= 0.0 || reaction < 0.0) {
    throw std::invalid_argument("kappa must be > 0 and reaction must be >= 0");
  }

  const std::size_t m = grid_n - 1;  // interior nodes per axis
  const std::size_t ndof = m * m;
  const double h = 1.0 / static_cast<double>(grid_n);
  const double area = 0.5 * h * h;

  auto dof_of = [grid_n, m](std::size_t ix, std::size_t iy) -> std::ptrdiff_t {
    if (ix == 0 || iy == 0 || ix == grid_n || iy == grid_n) {
      return -1;
    }
    return static_cast<std::ptrdiff_t>((iy - 1) * m + (ix - 1));
  };

  // Row-wise sparse accumulation (at most 7 nonzeros per interior P1 vertex on structured mesh)
  std::vector<std::vector<std::pair<std::size_t, double>>> rows(ndof);
  for (auto& r : rows) {
    r.reserve(7);
  }
  std::vector<double> rhs(ndof, 0.0);

  auto add_entry = [&rows](std::size_t r, std::size_t c, double val) {
    auto& row = rows[r];
    for (auto& kv : row) {
      if (kv.first == c) {
        kv.second += val;
        return;
      }
    }
    row.emplace_back(c, val);
  };

  // Local stiffness matrix for a right triangle (vertex 0 at the 90-degree corner):
  // K_e = (kappa / 2) * [[2, -1, -1], [-1, 1, 0], [-1, 0, 1]]
  const double k_half = 0.5 * kappa;
  const double ke[3][3] = {
      {2.0 * k_half, -k_half, -k_half},
      {-k_half, k_half, 0.0},
      {-k_half, 0.0, k_half},
  };
  // Local consistent mass matrix M_e = (reaction * area / 12) * [[2,1,1],[1,2,1],[1,1,2]]
  const double m_coeff = reaction * area / 12.0;

  auto assemble_triangle = [&](std::size_t ix0, std::size_t iy0, std::size_t ix1, std::size_t iy1,
                               std::size_t ix2, std::size_t iy2) {
    const std::ptrdiff_t dofs[3] = {dof_of(ix0, iy0), dof_of(ix1, iy1), dof_of(ix2, iy2)};
    const double x0 = static_cast<double>(ix0) * h;
    const double y0 = static_cast<double>(iy0) * h;
    const double x1 = static_cast<double>(ix1) * h;
    const double y1 = static_cast<double>(iy1) * h;
    const double x2 = static_cast<double>(ix2) * h;
    const double y2 = static_cast<double>(iy2) * h;

    // 3-point edge-midpoint quadrature (exact for quadratic polynomials)
    const double xm[3] = {0.5 * (x0 + x1), 0.5 * (x1 + x2), 0.5 * (x2 + x0)};
    const double ym[3] = {0.5 * (y0 + y1), 0.5 * (y1 + y2), 0.5 * (y2 + y0)};
    const double fm[3] = {
        rhs_f(xm[0], ym[0], kappa, reaction),
        rhs_f(xm[1], ym[1], kappa, reaction),
        rhs_f(xm[2], ym[2], kappa, reaction),
    };
    // Barycentric values of phi_0, phi_1, phi_2 at the 3 edge midpoints:
    // mid01 = (0.5, 0.5, 0), mid12 = (0, 0.5, 0.5), mid20 = (0.5, 0, 0.5)
    const double be[3] = {
        (area / 3.0) * (0.5 * fm[0] + 0.5 * fm[2]),
        (area / 3.0) * (0.5 * fm[0] + 0.5 * fm[1]),
        (area / 3.0) * (0.5 * fm[1] + 0.5 * fm[2]),
    };

    for (std::size_t a = 0; a < 3; ++a) {
      if (dofs[a] < 0) continue;
      const auto ra = static_cast<std::size_t>(dofs[a]);
      rhs[ra] += be[a];
      for (std::size_t b = 0; b < 3; ++b) {
        if (dofs[b] < 0) continue;
        const auto cb = static_cast<std::size_t>(dofs[b]);
        const double me = m_coeff * (a == b ? 2.0 : 1.0);
        add_entry(ra, cb, ke[a][b] + me);
      }
    }
  };

  for (std::size_t iy = 0; iy < grid_n; ++iy) {
    for (std::size_t ix = 0; ix < grid_n; ++ix) {
      // Lower-left right triangle: right angle at (ix, iy)
      assemble_triangle(ix, iy, ix + 1, iy, ix, iy + 1);
      // Upper-right right triangle: right angle at (ix + 1, iy + 1)
      assemble_triangle(ix + 1, iy + 1, ix, iy + 1, ix + 1, iy);
    }
  }

  // Convert to sorted CSR and extract Jacobi preconditioner diagonal
  CsrMatrix A;
  A.n = ndof;
  A.row_ptr.resize(ndof + 1, 0);
  std::vector<double> inv_diag(ndof, 1.0);
  for (std::size_t r = 0; r < ndof; ++r) {
    std::sort(rows[r].begin(), rows[r].end(),
              [](const auto& lhs, const auto& rhs_pair) { return lhs.first < rhs_pair.first; });
    A.row_ptr[r + 1] = A.row_ptr[r] + rows[r].size();
    for (const auto& [c, val] : rows[r]) {
      A.col_idx.push_back(c);
      A.values.push_back(val);
      if (c == r) {
        inv_diag[r] = 1.0 / val;
      }
    }
  }

  // Jacobi-preconditioned Conjugate Gradient
  std::vector<double> x(ndof, 0.0);
  std::vector<double> r = rhs;
  std::vector<double> z(ndof, 0.0);
  for (std::size_t i = 0; i < ndof; ++i) {
    z[i] = inv_diag[i] * r[i];
  }
  std::vector<double> p = z;
  std::vector<double> Ap(ndof, 0.0);

  const double rhs_norm = std::max(std::sqrt(dot(rhs, rhs)), 1e-30);
  double rz = dot(r, z);
  std::size_t iter = 0;
  double rel_res = std::sqrt(dot(r, r)) / rhs_norm;

  while (iter < max_iter && rel_res > tol) {
    A.matvec(p, Ap);
    const double pAp = dot(p, Ap);
    if (pAp <= 0.0) break;
    const double alpha = rz / pAp;
    for (std::size_t i = 0; i < ndof; ++i) {
      x[i] += alpha * p[i];
      r[i] -= alpha * Ap[i];
    }
    rel_res = std::sqrt(dot(r, r)) / rhs_norm;
    ++iter;
    if (rel_res <= tol) break;
    for (std::size_t i = 0; i < ndof; ++i) {
      z[i] = inv_diag[i] * r[i];
    }
    const double rz_new = dot(r, z);
    const double beta = rz_new / rz;
    for (std::size_t i = 0; i < ndof; ++i) {
      p[i] = z[i] + beta * p[i];
    }
    rz = rz_new;
  }

  // Expand to full (grid_n + 1) * (grid_n + 1) grid with zero Dirichlet boundary
  const std::size_t stride = grid_n + 1;
  std::vector<double> u_full(stride * stride, 0.0);
  for (std::size_t iy = 1; iy < grid_n; ++iy) {
    for (std::size_t ix = 1; ix < grid_n; ++ix) {
      u_full[iy * stride + ix] = x[(iy - 1) * m + (ix - 1)];
    }
  }

  // Compute exact L2 and H1 seminorm errors with 3-point midpoint quadrature per triangle
  double l2_sq = 0.0;
  double h1_sq = 0.0;

  auto eval_triangle_error = [&](std::size_t ix0, std::size_t iy0, std::size_t ix1, std::size_t iy1,
                                 std::size_t ix2, std::size_t iy2, double sign_dir) {
    const double u0 = u_full[iy0 * stride + ix0];
    const double u1 = u_full[iy1 * stride + ix1];
    const double u2 = u_full[iy2 * stride + ix2];
    const double x0 = static_cast<double>(ix0) * h;
    const double y0 = static_cast<double>(iy0) * h;
    const double x1 = static_cast<double>(ix1) * h;
    const double y1 = static_cast<double>(iy1) * h;
    const double x2 = static_cast<double>(ix2) * h;
    const double y2 = static_cast<double>(iy2) * h;

    // Constant P1 gradient on the right triangle
    const double gx_h = sign_dir * (u1 - u0) / h;
    const double gy_h = sign_dir * (u2 - u0) / h;

    const double xm[3] = {0.5 * (x0 + x1), 0.5 * (x1 + x2), 0.5 * (x2 + x0)};
    const double ym[3] = {0.5 * (y0 + y1), 0.5 * (y1 + y2), 0.5 * (y2 + y0)};
    const double um[3] = {0.5 * (u0 + u1), 0.5 * (u1 + u2), 0.5 * (u2 + u0)};

    for (std::size_t q = 0; q < 3; ++q) {
      const double diff = um[q] - exact_u(xm[q], ym[q]);
      l2_sq += (area / 3.0) * diff * diff;
      const auto [gx_ex, gy_ex] = exact_grad(xm[q], ym[q]);
      const double dgx = gx_h - gx_ex;
      const double dgy = gy_h - gy_ex;
      h1_sq += (area / 3.0) * (dgx * dgx + dgy * dgy);
    }
  };

  for (std::size_t iy = 0; iy < grid_n; ++iy) {
    for (std::size_t ix = 0; ix < grid_n; ++ix) {
      eval_triangle_error(ix, iy, ix + 1, iy, ix, iy + 1, +1.0);
      eval_triangle_error(ix + 1, iy + 1, ix, iy + 1, ix + 1, iy, -1.0);
    }
  }

  return Fem2DResult{
      .grid_n = grid_n,
      .h = h,
      .num_dofs = ndof,
      .cg_iterations = iter,
      .cg_residual = rel_res,
      .l2_error = std::sqrt(l2_sq),
      .h1_seminorm_error = std::sqrt(h1_sq),
      .u = std::move(u_full),
  };
}

std::vector<ConvergenceRow> fem_convergence_study(const std::vector<std::size_t>& grid_sizes,
                                                  double kappa, double reaction) {
  std::vector<ConvergenceRow> rows;
  rows.reserve(grid_sizes.size());
  for (std::size_t i = 0; i < grid_sizes.size(); ++i) {
    const auto res = solve_fem_2d(grid_sizes[i], kappa, reaction);
    double l2_rate = 0.0;
    double h1_rate = 0.0;
    if (i > 0) {
      const double log_h = std::log(rows[i - 1].h / res.h);
      l2_rate = std::log(rows[i - 1].l2_error / res.l2_error) / log_h;
      h1_rate = std::log(rows[i - 1].h1_seminorm_error / res.h1_seminorm_error) / log_h;
    }
    rows.push_back(ConvergenceRow{
        .grid_n = res.grid_n,
        .h = res.h,
        .l2_error = res.l2_error,
        .h1_seminorm_error = res.h1_seminorm_error,
        .l2_rate = l2_rate,
        .h1_rate = h1_rate,
        .cg_iterations = res.cg_iterations,
    });
  }
  return rows;
}

}  // namespace inverse_uq
