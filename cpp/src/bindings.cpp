#include <nanobind/nanobind.h>
#include <nanobind/stl/vector.h>

#include "inverse_uq/fem2d.hpp"
#include "inverse_uq/zernike.hpp"

namespace nb = nanobind;

NB_MODULE(_core, m) {
  m.doc() = "C++20 2D P1 FEM solver and Noll Zernike Levenberg-Marquardt wavefront core";

  nb::class_<inverse_uq::Fem2DResult>(m, "Fem2DResult")
      .def_ro("grid_n", &inverse_uq::Fem2DResult::grid_n)
      .def_ro("h", &inverse_uq::Fem2DResult::h)
      .def_ro("num_dofs", &inverse_uq::Fem2DResult::num_dofs)
      .def_ro("cg_iterations", &inverse_uq::Fem2DResult::cg_iterations)
      .def_ro("cg_residual", &inverse_uq::Fem2DResult::cg_residual)
      .def_ro("l2_error", &inverse_uq::Fem2DResult::l2_error)
      .def_ro("h1_seminorm_error", &inverse_uq::Fem2DResult::h1_seminorm_error)
      .def_ro("u", &inverse_uq::Fem2DResult::u);

  nb::class_<inverse_uq::ConvergenceRow>(m, "ConvergenceRow")
      .def_ro("grid_n", &inverse_uq::ConvergenceRow::grid_n)
      .def_ro("h", &inverse_uq::ConvergenceRow::h)
      .def_ro("l2_error", &inverse_uq::ConvergenceRow::l2_error)
      .def_ro("h1_seminorm_error", &inverse_uq::ConvergenceRow::h1_seminorm_error)
      .def_ro("l2_rate", &inverse_uq::ConvergenceRow::l2_rate)
      .def_ro("h1_rate", &inverse_uq::ConvergenceRow::h1_rate)
      .def_ro("cg_iterations", &inverse_uq::ConvergenceRow::cg_iterations);

  nb::class_<inverse_uq::ZernikeFitResult>(m, "ZernikeFitResult")
      .def_ro("coeffs", &inverse_uq::ZernikeFitResult::coeffs)
      .def_ro("irradiance", &inverse_uq::ZernikeFitResult::irradiance)
      .def_ro("visibility", &inverse_uq::ZernikeFitResult::visibility)
      .def_ro("rmse_intensity", &inverse_uq::ZernikeFitResult::rmse_intensity)
      .def_ro("iterations", &inverse_uq::ZernikeFitResult::iterations)
      .def_ro("converged", &inverse_uq::ZernikeFitResult::converged);

  m.def("solve_fem_2d", &inverse_uq::solve_fem_2d, nb::arg("grid_n"), nb::arg("kappa") = 1.0,
        nb::arg("reaction") = 0.0, nb::arg("tol") = 1e-12, nb::arg("max_iter") = 20000);
  m.def("fem_convergence_study", &inverse_uq::fem_convergence_study, nb::arg("grid_sizes"),
        nb::arg("kappa") = 1.0, nb::arg("reaction") = 0.0);
  m.def("eval_zernike_basis", &inverse_uq::eval_zernike_basis, nb::arg("x"), nb::arg("y"),
        nb::arg("n_modes") = inverse_uq::kMaxZernikeModes);
  m.def("simulate_interferogram", &inverse_uq::simulate_interferogram, nb::arg("basis"),
        nb::arg("n_points"), nb::arg("n_modes"), nb::arg("coeffs"), nb::arg("phase_shifts"),
        nb::arg("irradiance") = 1.0, nb::arg("visibility") = 0.85);
  m.def("fit_zernike_lm", &inverse_uq::fit_zernike_lm, nb::arg("basis"), nb::arg("n_points"),
        nb::arg("n_modes"), nb::arg("measured"), nb::arg("phase_shifts"),
        nb::arg("initial_coeffs"), nb::arg("initial_irradiance") = 1.0,
        nb::arg("initial_visibility") = 0.8, nb::arg("max_iter") = 80, nb::arg("tol") = 1e-10);
}
