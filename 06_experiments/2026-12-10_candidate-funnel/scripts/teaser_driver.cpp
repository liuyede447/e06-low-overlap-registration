// C entry point for the official TEASER++ solver, called from Python with ctypes. Plan: results/baselines_official/plan_mac_teaser.md.
#include <teaser/registration.h>

// src, dst: n x 3 points, row major. T: 4 x 4, row major. Returns the size of the maximum clique; 0 when there is no valid solution, and T is then the identity.
extern "C" int teaser_solve(int n, const double* src, const double* dst, double noise_bound, double clique_seconds, int threads, double* T) {
  using S = teaser::RobustRegistrationSolver;
  S::Params p;  // values of the official 3DMatch example (examples/teaser_python_3dsmooth), except the time limit
  p.cbar2 = 1;
  p.noise_bound = noise_bound;
  p.estimate_scaling = false;
  p.rotation_estimation_algorithm = S::ROTATION_ESTIMATION_ALGORITHM::GNC_TLS;
  p.rotation_gnc_factor = 1.4;
  p.rotation_max_iterations = 100;
  p.rotation_cost_threshold = 1e-12;
  p.inlier_selection_mode = S::INLIER_SELECTION_MODE::PMC_EXACT;
  p.max_clique_time_limit = clique_seconds;
  p.max_clique_num_threads = threads;
  Eigen::Map<const Eigen::Matrix<double, 3, Eigen::Dynamic>> a(src, 3, n), b(dst, 3, n);
  S solver(p);
  auto s = solver.solve(a, b);
  Eigen::Map<Eigen::Matrix<double, 4, 4, Eigen::RowMajor>> M(T);
  M.setIdentity();
  if (!s.valid) return 0;
  M.topLeftCorner<3, 3>() = s.rotation;
  M.topRightCorner<3, 1>() = s.translation;
  return static_cast<int>(solver.getInlierMaxClique().size());
}
