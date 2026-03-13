#include <pclomp/ndt_omp.h>
#include <chrono>
#include <iostream>
#include <iomanip>
/*
 * Software License Agreement (BSD License)
 *
 *  Point Cloud Library (PCL) - www.pointclouds.org
 *  Copyright (c) 2010-2011, Willow Garage, Inc.
 *  Copyright (c) 2012-, Open Perception, Inc.
 *
 *  All rights reserved.
 *
 *  Redistribution and use in source and binary forms, with or without
 *  modification, are permitted provided that the following conditions
 *  are met:
 *
 *   * Redistributions of source code must retain the above copyright
 *     notice, this list of conditions and the following disclaimer.
 *   * Redistributions in binary form must reproduce the above
 *     copyright notice, this list of conditions and the following
 *     disclaimer in the documentation and/or other materials provided
 *     with the distribution.
 *   * Neither the name of the copyright holder(s) nor the names of its
 *     contributors may be used to endorse or promote products derived
 *     from this software without specific prior written permission.
 *
 *  THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
 *  "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
 *  LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS
 *  FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE
 *  COPYRIGHT OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT,
 *  INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING,
 *  BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
 *  LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
 *  CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT
 *  LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN
 *  ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
 *  POSSIBILITY OF SUCH DAMAGE.
 *
 * $Id$
 *
 */

#ifndef PCL_REGISTRATION_NDT_OMP_IMPL_H_
#define PCL_REGISTRATION_NDT_OMP_IMPL_H_

//////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
template<typename PointSource, typename PointTarget>
pclomp::NormalDistributionsTransform<PointSource, PointTarget>::NormalDistributionsTransform ()
  : target_cells_ ()
  , resolution_ (1.0f)
  , step_size_ (0.1)
  , outlier_ratio_ (0.55)
  , gauss_d1_ ()
  , gauss_d2_ ()
  , gauss_d3_ ()
  , trans_probability_ ()
  , j_ang_a_ (), j_ang_b_ (), j_ang_c_ (), j_ang_d_ (), j_ang_e_ (), j_ang_f_ (), j_ang_g_ (), j_ang_h_ ()
  , h_ang_a2_ (), h_ang_a3_ (), h_ang_b2_ (), h_ang_b3_ (), h_ang_c2_ (), h_ang_c3_ (), h_ang_d1_ (), h_ang_d2_ ()
  , h_ang_d3_ (), h_ang_e1_ (), h_ang_e2_ (), h_ang_e3_ (), h_ang_f1_ (), h_ang_f2_ (), h_ang_f3_ ()
{
  reg_name_ = "NormalDistributionsTransform";

  double gauss_c1, gauss_c2;

  // Initializes the gaussian fitting parameters (eq. 6.8) [Magnusson 2009]
  gauss_c1 = 10.0 * (1 - outlier_ratio_);
  gauss_c2 = outlier_ratio_ / pow (resolution_, 3);
  gauss_d3_ = -log (gauss_c2);
  gauss_d1_ = -log ( gauss_c1 + gauss_c2 ) - gauss_d3_;
  gauss_d2_ = -2 * log ((-log ( gauss_c1 * exp ( -0.5 ) + gauss_c2 ) - gauss_d3_) / gauss_d1_);

  transformation_epsilon_ = 0.1;
  max_iterations_ = 35;

  search_method = DIRECT7;
  num_threads_ = omp_get_max_threads();
  // this->force_no_recompute_ = true;
target_cells_.setLeafSize(resolution_, resolution_, resolution_);
}


//////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Static variables for timing statistics
static double g_iter_svd_total = 0;
static double g_iter_step_length_total = 0;
static double g_iter_transform_update_total = 0;
static int g_iter_count = 0;
static double g_deriv_alloc_time = 0;
static double g_deriv_angle_time = 0;
static double g_deriv_parallel_total = 0;
static double g_deriv_max_neighbor = 0;
static double g_deriv_max_point_deriv = 0;
static double g_deriv_max_update = 0;
static double g_deriv_accum_time = 0;
static double g_deriv_total_time = 0;
static std::vector<double> g_deriv_thread_max_neighbor;
static std::vector<double> g_deriv_thread_max_point_deriv;
static std::vector<double> g_deriv_thread_max_update;
static double g_step_total_time = 0;
static double g_step_initial_phase_time = 0;
static double g_step_linesearch_time = 0;
static double g_step_aux_local_time = 0;
static double g_step_matrix_build_local_time = 0;
static double g_step_point_transform_local_time = 0;
static double g_step_first_deriv_local_time = 0;
static double g_step_hessian_time = 0;
static int g_step_iterations = 0;
static double g_step_trial_time = 0;
static double g_step_matrix_build_loop_time = 0;
static double g_step_point_transform_loop_time = 0;
static double g_step_derivatives_time = 0;
static double g_step_interval_time = 0;
static double g_update_deriv_total_time = 0;
static double g_update_deriv_avg_time = 0;
static double g_update_deriv_max_time = 0;
static double g_update_deriv_min_time = 1e9;
static int g_update_deriv_call_count = 0;
static std::vector<double> g_update_deriv_thread_total_time;
static std::vector<int> g_update_deriv_thread_call_count;
static std::vector<double> g_update_deriv_thread_max_time;
static std::vector<double> g_update_deriv_thread_min_time;
// Thread-local neighbor search timing and point count
static std::vector<double> g_deriv_thread_neighbor_time;
static std::vector<int> g_deriv_thread_point_count;

template<typename PointSource, typename PointTarget> void
pclomp::NormalDistributionsTransform<PointSource, PointTarget>::computeTransformation (PointCloudSource &output, const Eigen::Matrix4f &guess)
{
  auto t_start = std::chrono::high_resolution_clock::now();
  
  nr_iterations_ = 0;
  converged_ = false;

  double gauss_c1, gauss_c2;

  // Initializes the gaussian fitting parameters (eq. 6.8) [Magnusson 2009]
  gauss_c1 = 10 * (1 - outlier_ratio_);
  gauss_c2 = outlier_ratio_ / pow (resolution_, 3);
  gauss_d3_ = -log (gauss_c2);
  gauss_d1_ = -log ( gauss_c1 + gauss_c2 ) - gauss_d3_;
  gauss_d2_ = -2 * log ((-log ( gauss_c1 * exp ( -0.5 ) + gauss_c2 ) - gauss_d3_) / gauss_d1_);

  auto t_init_end = std::chrono::high_resolution_clock::now();
  double init_time = std::chrono::duration<double, std::milli>(t_init_end - t_start).count();

  // Reset timing statistics
  g_iter_count = 0;
  g_iter_svd_total = 0;
  g_iter_step_length_total = 0;
  g_iter_transform_update_total = 0;
  
  double guess_transform_time = 0;
  if (guess != Eigen::Matrix4f::Identity ())
  {
    // Initialise final transformation to the guessed one
    final_transformation_ = guess;
    // Apply guessed transformation prior to search for neighbours
    auto t_guess_start = std::chrono::high_resolution_clock::now();
    transformPointCloud (output, output, guess);
    auto t_guess_end = std::chrono::high_resolution_clock::now();
    guess_transform_time = std::chrono::duration<double, std::milli>(t_guess_end - t_guess_start).count();
  }

  Eigen::Transform<float, 3, Eigen::Affine, Eigen::ColMajor> eig_transformation;
  eig_transformation.matrix () = final_transformation_;

  // Convert initial guess matrix to 6 element transformation vector
  Eigen::Matrix<double, 6, 1> p, delta_p, score_gradient;
  Eigen::Vector3f init_translation = eig_transformation.translation ();
  Eigen::Vector3f init_rotation = eig_transformation.rotation ().eulerAngles (0, 1, 2);
  p << init_translation (0), init_translation (1), init_translation (2),
  init_rotation (0), init_rotation (1), init_rotation (2);

  Eigen::Matrix<double, 6, 6> hessian;

  double score = 0;
  double delta_p_norm;

  // Calculate derivatives of initial transform vector, subsequent derivative calculations are done in the step length determination.
  auto t_first_deriv_start = std::chrono::high_resolution_clock::now();
  score = computeDerivatives (score_gradient, hessian, output, p);
  auto t_first_deriv_end = std::chrono::high_resolution_clock::now();
  double first_deriv_time = std::chrono::duration<double, std::milli>(t_first_deriv_end - t_first_deriv_start).count();

  // Store per-iteration timing
  std::vector<double> iteration_times;
  std::vector<double> iteration_svd_times;
  std::vector<double> iteration_step_times;

  while (!converged_)
  {
    auto t_iter_start = std::chrono::high_resolution_clock::now();
    
    // Store previous transformation
    previous_transformation_ = transformation_;

    // Solve for decent direction using newton method, line 23 in Algorithm 2 [Magnusson 2009]
    auto t_svd_start = std::chrono::high_resolution_clock::now();
    Eigen::JacobiSVD<Eigen::Matrix<double, 6, 6> > sv (hessian, Eigen::ComputeFullU | Eigen::ComputeFullV);
    // Negative for maximization as opposed to minimization
    delta_p = sv.solve (-score_gradient);
    auto t_svd_end = std::chrono::high_resolution_clock::now();
    double svd_time = std::chrono::duration<double, std::milli>(t_svd_end - t_svd_start).count();

    //Calculate step length with guaranteed sufficient decrease [More, Thuente 1994]
    delta_p_norm = delta_p.norm ();

    if (delta_p_norm == 0 || delta_p_norm != delta_p_norm)
    {
      trans_probability_ = score / static_cast<double> (input_->points.size ());
      converged_ = delta_p_norm == delta_p_norm;
      
      auto t_end = std::chrono::high_resolution_clock::now();
      double total_time = std::chrono::duration<double, std::milli>(t_end - t_start).count();
      
      // Print timing summary
      std::cout << std::endl;
      std::cout << "[===== computeTransformation =====]" << std::endl;
      std::cout << "├── Initialization: " << std::fixed << std::setprecision(2) << init_time << " ms" << std::endl;
      if (guess_transform_time > 0) {
        std::cout << "├── Initial Guess Transform: " << std::fixed << std::setprecision(2) << guess_transform_time << " ms" << std::endl;
      }
      std::cout << "├── First computeDerivatives: " << std::fixed << std::setprecision(2) << first_deriv_time << " ms" << std::endl;
      std::cout << "│   ├── Alloc: " << std::fixed << std::setprecision(2) << g_deriv_alloc_time << " ms" << std::endl;
      std::cout << "│   ├── Angle Compute: " << std::fixed << std::setprecision(2) << g_deriv_angle_time << " ms" << std::endl;
      std::cout << "│   ├── Parallel Total: " << std::fixed << std::setprecision(2) << g_deriv_parallel_total << " ms" << std::endl;
      std::cout << "│   │   ├── Neighbor Search (max): " << std::fixed << std::setprecision(2) << g_deriv_max_neighbor << " ms" << std::endl;
      std::cout << "│   │   ├── Point Deriv (max): " << std::fixed << std::setprecision(2) << g_deriv_max_point_deriv << " ms" << std::endl;
      std::cout << "│   │   └── Update Derivatives (max): " << std::fixed << std::setprecision(2) << g_deriv_max_update << " ms" << std::endl;
      // Print per-thread neighbor search statistics
      std::cout << "│   │   ├── Per-Thread Neighbor Stats:" << std::endl;
      double total_neighbor = 0;
      int total_points = 0;
      for (int i = 0; i < num_threads_; i++) {
        double avg = g_deriv_thread_point_count[i] > 0 ? g_deriv_thread_neighbor_time[i] / g_deriv_thread_point_count[i] : 0;
        std::cout << "│   │   │   ├── Thread " << i << ": time=" << std::fixed << std::setprecision(2) << g_deriv_thread_neighbor_time[i] 
                  << " ms, points=" << g_deriv_thread_point_count[i] 
                  << ", avg=" << std::fixed << std::setprecision(4) << avg << " ms/point" << std::endl;
        total_neighbor += g_deriv_thread_neighbor_time[i];
        total_points += g_deriv_thread_point_count[i];
      }
      double overall_avg = (num_threads_ > 0 && total_points > 0) ? (total_neighbor / total_points / num_threads_) : 0;
      std::cout << "│   │   └── Overall Avg: total=" << std::fixed << std::setprecision(2) << total_neighbor 
                << " ms, total_points=" << total_points 
                << ", avg=" << std::fixed << std::setprecision(4) << overall_avg << " ms/point/thread" << std::endl;
      std::cout << "│   ├── Accumulate: " << std::fixed << std::setprecision(2) << g_deriv_accum_time << " ms" << std::endl;
      std::cout << "│   └── Total: " << std::fixed << std::setprecision(2) << g_deriv_total_time << " ms" << std::endl;
      std::cout << "└── Main Iteration Loop (" << nr_iterations_ << " iterations): " << std::fixed << std::setprecision(2) << (total_time - init_time - guess_transform_time - first_deriv_time) << " ms" << std::endl;
      
      return;
    }

    delta_p.normalize ();
    auto t_step_start = std::chrono::high_resolution_clock::now();
    delta_p_norm = computeStepLengthMT (p, delta_p, delta_p_norm, step_size_, transformation_epsilon_ / 2, score, score_gradient, hessian, output);
    auto t_step_end = std::chrono::high_resolution_clock::now();
    double step_time = std::chrono::duration<double, std::milli>(t_step_end - t_step_start).count();
    delta_p *= delta_p_norm;

    auto t_transform_start = std::chrono::high_resolution_clock::now();
    transformation_ = (Eigen::Translation<float, 3> (static_cast<float> (delta_p (0)), static_cast<float> (delta_p (1)), static_cast<float> (delta_p (2))) *
                       Eigen::AngleAxis<float> (static_cast<float> (delta_p (3)), Eigen::Vector3f::UnitX ()) *
                       Eigen::AngleAxis<float> (static_cast<float> (delta_p (4)), Eigen::Vector3f::UnitY ()) *
                       Eigen::AngleAxis<float> (static_cast<float> (delta_p (5)), Eigen::Vector3f::UnitZ ())).matrix ();
    auto t_transform_end = std::chrono::high_resolution_clock::now();
    double transform_time = std::chrono::duration<double, std::milli>(t_transform_end - t_transform_start).count();

    p = p + delta_p;

    // Update Visualizer (untested)
    if (update_visualizer_ != 0)
      update_visualizer_ (output, std::vector<int>(), *target_, std::vector<int>() );

    if (nr_iterations_ > max_iterations_ ||
        (nr_iterations_ && (std::fabs (delta_p_norm) < transformation_epsilon_)))
    {
      converged_ = true;
    }

    nr_iterations_++;
    
    auto t_iter_end = std::chrono::high_resolution_clock::now();
    double iter_time = std::chrono::duration<double, std::milli>(t_iter_end - t_iter_start).count();
    iteration_times.push_back(iter_time);
    iteration_svd_times.push_back(svd_time);
    iteration_step_times.push_back(step_time);
  }

  // Store transformation probability. The relative differences within each scan registration are accurate
  // but the normalization constants need to be modified for it to be globally accurate
  trans_probability_ = score / static_cast<double> (input_->points.size ());
  
  auto t_end = std::chrono::high_resolution_clock::now();
  double total_time = std::chrono::duration<double, std::milli>(t_end - t_start).count();
  
  // Print detailed timing summary
  std::cout << std::endl;
  std::cout << "[===== computeTransformation =====]" << std::endl;
  std::cout << "├── Initialization: " << std::fixed << std::setprecision(2) << init_time << " ms" << std::endl;
  if (guess_transform_time > 0) {
    std::cout << "├── Initial Guess Transform: " << std::fixed << std::setprecision(2) << guess_transform_time << " ms" << std::endl;
  }
  std::cout << "├── First computeDerivatives: " << std::fixed << std::setprecision(2) << first_deriv_time << " ms" << std::endl;
  std::cout << "│   ├── Alloc: " << std::fixed << std::setprecision(2) << g_deriv_alloc_time << " ms" << std::endl;
  std::cout << "│   ├── Angle Compute: " << std::fixed << std::setprecision(2) << g_deriv_angle_time << " ms" << std::endl;
  std::cout << "│   ├── Parallel Total: " << std::fixed << std::setprecision(2) << g_deriv_parallel_total << " ms" << std::endl;
  std::cout << "│   │   ├── Neighbor Search (max): " << std::fixed << std::setprecision(2) << g_deriv_max_neighbor << " ms" << std::endl;
  std::cout << "│   │   ├── Point Deriv (max): " << std::fixed << std::setprecision(2) << g_deriv_max_point_deriv << " ms" << std::endl;
  std::cout << "│   │   └── Update Derivatives (max): " << std::fixed << std::setprecision(2) << g_deriv_max_update << " ms" << std::endl;
  // Print per-thread neighbor search statistics
  std::cout << "│   │   ├── Per-Thread Neighbor Stats:" << std::endl;
  double total_neighbor = 0;
  int total_points = 0;
  for (int i = 0; i < num_threads_; i++) {
    double avg = g_deriv_thread_point_count[i] > 0 ? g_deriv_thread_neighbor_time[i] / g_deriv_thread_point_count[i] : 0;
    std::cout << "│   │   │   ├── Thread " << i << ": time=" << std::fixed << std::setprecision(2) << g_deriv_thread_neighbor_time[i] 
              << " ms, points=" << g_deriv_thread_point_count[i] 
              << ", avg=" << std::fixed << std::setprecision(4) << avg << " ms/point" << std::endl;
    total_neighbor += g_deriv_thread_neighbor_time[i];
    total_points += g_deriv_thread_point_count[i];
  }
  double overall_avg = (num_threads_ > 0 && total_points > 0) ? (total_neighbor / total_points / num_threads_) : 0;
  std::cout << "│   │   └── Overall Avg: total=" << std::fixed << std::setprecision(2) << total_neighbor 
            << " ms, total_points=" << total_points 
            << ", avg=" << std::fixed << std::setprecision(4) << overall_avg << " ms/point/thread" << std::endl;
  std::cout << "│   ├── Accumulate: " << std::fixed << std::setprecision(2) << g_deriv_accum_time << " ms" << std::endl;
  std::cout << "│   └── Total: " << std::fixed << std::setprecision(2) << g_deriv_total_time << " ms" << std::endl;
  std::cout << "└── Main Iteration Loop (" << iteration_times.size() << " iterations): " << std::fixed << std::setprecision(2) << (total_time - init_time - guess_transform_time - first_deriv_time) << " ms" << std::endl;
  
  for (size_t i = 0; i < iteration_times.size(); i++) {
    std::cout << "    ├── Iter #" << (i+1) << ": " << std::fixed << std::setprecision(2) << iteration_times[i] << " ms" << std::endl;
    std::cout << "    │   ├── SVD: " << std::fixed << std::setprecision(2) << iteration_svd_times[i] << " ms" << std::endl;
    std::cout << "    │   └── computeStepLengthMT: " << std::fixed << std::setprecision(2) << iteration_step_times[i] << " ms" << std::endl;
    std::cout << "    │       ├── Aux Function: " << std::fixed << std::setprecision(2) << g_step_aux_local_time << " ms" << std::endl;
    std::cout << "    │       ├── Matrix Build: " << std::fixed << std::setprecision(2) << g_step_matrix_build_local_time << " ms" << std::endl;
    std::cout << "    │       ├── Point Transform: " << std::fixed << std::setprecision(2) << g_step_point_transform_local_time << " ms" << std::endl;
    std::cout << "    │       ├── First computeDerivatives: " << std::fixed << std::setprecision(2) << g_step_first_deriv_local_time << " ms" << std::endl;
    std::cout << "    │       ├── Line Search (" << g_step_iterations << " iters): " << std::fixed << std::setprecision(2) << g_step_linesearch_time << " ms" << std::endl;
    std::cout << "    │       │   ├── Trial Selection: " << std::fixed << std::setprecision(2) << g_step_trial_time << " ms/iter" << std::endl;
    std::cout << "    │       │   ├── Matrix Build Loop: " << std::fixed << std::setprecision(2) << g_step_matrix_build_loop_time << " ms/iter" << std::endl;
    std::cout << "    │       │   ├── Point Transform Loop: " << std::fixed << std::setprecision(2) << g_step_point_transform_loop_time << " ms/iter" << std::endl;
    std::cout << "    │       │   ├── Derivatives: " << std::fixed << std::setprecision(2) << g_step_derivatives_time << " ms/iter" << std::endl;
    std::cout << "    │       │   └── Interval Update: " << std::fixed << std::setprecision(2) << g_step_interval_time << " ms/iter" << std::endl;
    std::cout << "    │       └── Hessian: " << std::fixed << std::setprecision(2) << g_step_hessian_time << " ms" << std::endl;
  }
  
  double avg_iter_time = 0;
  double avg_svd_time = 0;
  double avg_step_time = 0;
  if (!iteration_times.empty()) {
    for (double t : iteration_times) avg_iter_time += t;
    for (double t : iteration_svd_times) avg_svd_time += t;
    for (double t : iteration_step_times) avg_step_time += t;
    avg_iter_time /= iteration_times.size();
    avg_svd_time /= iteration_svd_times.size();
    avg_step_time /= iteration_step_times.size();
  }
  std::cout << "    └── [Summary] Avg: " << std::fixed << std::setprecision(2) << avg_iter_time << " ms/iter" << std::endl;
  std::cout << "        ├── Avg SVD: " << std::fixed << std::setprecision(2) << avg_svd_time << " ms" << std::endl;
  std::cout << "        └── Avg computeStepLengthMT: " << std::fixed << std::setprecision(2) << avg_step_time << " ms" << std::endl;
  std::cout << "[Total] " << std::fixed << std::setprecision(2) << total_time << " ms" << std::endl;
}

#ifndef _OPENMP
int omp_get_max_threads() { return 1; }
int omp_get_thread_num() { return 0; }
#endif

//////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
template<typename PointSource, typename PointTarget> double
pclomp::NormalDistributionsTransform<PointSource, PointTarget>::computeDerivatives(Eigen::Matrix<double, 6, 1> &score_gradient,
	Eigen::Matrix<double, 6, 6> &hessian,
	PointCloudSource &trans_cloud,
	Eigen::Matrix<double, 6, 1> &p,
	bool compute_hessian)
{
	auto t_first_deriv_start = std::chrono::high_resolution_clock::now();
	
	score_gradient.setZero();
	hessian.setZero();
	double score = 0;

  // Allocate per-thread storage instead of per-point storage
  std::vector<double> scores(num_threads_);
  std::vector<Eigen::Matrix<double, 6, 1>, Eigen::aligned_allocator<Eigen::Matrix<double, 6, 1>>> score_gradients(num_threads_);
  std::vector<Eigen::Matrix<double, 6, 6>, Eigen::aligned_allocator<Eigen::Matrix<double, 6, 6>>> hessians(num_threads_);
  for (int i = 0; i < num_threads_; i++) {
    scores[i] = 0;
    score_gradients[i].setZero();
    hessians[i].setZero();
  }

	// Precompute Angular Derivatives (eq. 6.19 and 6.21)[Magnusson 2009]
	auto t_angle_start = std::chrono::high_resolution_clock::now();
	computeAngleDerivatives(p);
	auto t_angle_end = std::chrono::high_resolution_clock::now();
	g_deriv_angle_time = std::chrono::duration<double, std::milli>(t_angle_end - t_angle_start).count();

  std::vector<std::vector<TargetGridLeafConstPtr>> neighborhoods(num_threads_);
  std::vector<std::vector<float>> distancess(num_threads_);

	// Update gradient and hessian for each point, line 17 in Algorithm 2 [Magnusson 2009]
	
	// Thread-local timing
	std::vector<double> thread_neighbor_time(num_threads_, 0);
	std::vector<double> thread_pointderiv_time(num_threads_, 0);
	std::vector<double> thread_update_time(num_threads_, 0);
	std::vector<double> thread_max_neighbor(num_threads_, 0);
	std::vector<double> thread_max_pointderiv(num_threads_, 0);
	std::vector<double> thread_max_update(num_threads_, 0);
	std::vector<int> thread_update_count(num_threads_, 0);
	std::vector<double> thread_update_max_time(num_threads_, 0);
	std::vector<double> thread_update_min_time(num_threads_, 1e9);
	std::vector<int> thread_point_count(num_threads_, 0);
	
	auto t_parallel_start = std::chrono::high_resolution_clock::now();
	
#pragma omp parallel for num_threads(num_threads_) schedule(guided, 8)
	for (std::size_t idx = 0; idx < input_->points.size(); idx++)
	{
		int thread_n = omp_get_thread_num();
		
		auto t_point_start = std::chrono::high_resolution_clock::now();
		
		// Count points processed by this thread
		thread_point_count[thread_n]++;

		// Original Point and Transformed Point
		PointSource x_pt, x_trans_pt;
		// Original Point and Transformed Point (for math)
		Eigen::Vector3d x, x_trans;
		// Occupied Voxel
		TargetGridLeafConstPtr cell;
		// Inverse Covariance of Occupied Voxel
		Eigen::Matrix3d c_inv;

		// Initialize Point Gradient and Hessian
		Eigen::Matrix<float, 4, 6> point_gradient_;
		Eigen::Matrix<float, 24, 6> point_hessian_;
		point_gradient_.setZero();
		point_gradient_.block<3, 3>(0, 0).setIdentity();
		point_hessian_.setZero();

		x_trans_pt = trans_cloud.points[idx];

		auto& neighborhood = neighborhoods[thread_n];
		auto& distances = distancess[thread_n];

		// Find neighbors (Radius search has been experimentally faster than direct neighbor checking.
		auto t_neighbor_start = std::chrono::high_resolution_clock::now();
		target_cells_.getNeighborhoodAtPoint7(x_trans_pt, neighborhood);
		auto t_neighbor_end = std::chrono::high_resolution_clock::now();
		double neighbor_time = std::chrono::duration<double, std::milli>(t_neighbor_end - t_neighbor_start).count();
		thread_neighbor_time[thread_n] += neighbor_time;
		if (neighbor_time > thread_max_neighbor[thread_n]) thread_max_neighbor[thread_n] = neighbor_time;

		double score_pt = 0;
		Eigen::Matrix<double, 6, 1> score_gradient_pt = Eigen::Matrix<double, 6, 1>::Zero();
		Eigen::Matrix<double, 6, 6> hessian_pt = Eigen::Matrix<double, 6, 6>::Zero();

		x_pt = input_->points[idx];
		x = Eigen::Vector3d(x_pt.x, x_pt.y, x_pt.z);
		
		auto t_pointderiv_start = std::chrono::high_resolution_clock::now();
    computePointDerivatives(x, point_gradient_, point_hessian_);
		auto t_pointderiv_end = std::chrono::high_resolution_clock::now();
		double pointderiv_time = std::chrono::duration<double, std::milli>(t_pointderiv_end - t_pointderiv_start).count();
		thread_pointderiv_time[thread_n] += pointderiv_time;
		if (pointderiv_time > thread_max_pointderiv[thread_n]) thread_max_pointderiv[thread_n] = pointderiv_time;

		for (typename std::vector<TargetGridLeafConstPtr>::iterator neighborhood_it = neighborhood.begin(); neighborhood_it != neighborhood.end(); neighborhood_it++)
		{
			cell = *neighborhood_it;
			x_trans = Eigen::Vector3d(x_trans_pt.x, x_trans_pt.y, x_trans_pt.z);

			// Denorm point, x_k' in Equations 6.12 and 6.13 [Magnusson 2009]
			x_trans -= cell->getMean();
			// Uses precomputed covariance for speed.
			c_inv = cell->getInverseCov();

			// Compute derivative of transform function w.r.t. transform vector, J_E and H_E in Equations 6.18 and 6.20 [Magnusson 2009]
			auto t_update_start = std::chrono::high_resolution_clock::now();
			// Update score, gradient and hessian, lines 19-21 in Algorithm 2, according to Equations 6.10, 6.12 and 6.13, respectively [Magnusson 2009]
			score_pt += updateDerivatives(score_gradient_pt, hessian_pt, point_gradient_, point_hessian_, x_trans, c_inv, compute_hessian);
			auto t_update_end = std::chrono::high_resolution_clock::now();
			double update_time = std::chrono::duration<double, std::milli>(t_update_end - t_update_start).count();
			thread_update_time[thread_n] += update_time;
			thread_update_count[thread_n]++;
			if (update_time > thread_update_max_time[thread_n]) thread_update_max_time[thread_n] = update_time;
			if (update_time < thread_update_min_time[thread_n]) thread_update_min_time[thread_n] = update_time;
		}

    // Accumulate into per-thread storage instead of per-point storage
    scores[thread_n] += score_pt;
    score_gradients[thread_n].noalias() += score_gradient_pt;
    hessians[thread_n].noalias() += hessian_pt;
    
    auto t_point_end = std::chrono::high_resolution_clock::now();
  }
	
	auto t_parallel_end = std::chrono::high_resolution_clock::now();
	g_deriv_parallel_total = std::chrono::duration<double, std::milli>(t_parallel_end - t_parallel_start).count();
	
	// Aggregate thread-local timing and store for printing
	g_deriv_max_neighbor = 0;
	g_deriv_max_point_deriv = 0;
	g_deriv_max_update = 0;
	double total_update_time = 0;
	int total_update_count = 0;
	double min_update_time = 1e9;
	double total_neighbor_time = 0;
	int total_point_count = 0;
	for (int i = 0; i < num_threads_; i++) {
		if (thread_max_neighbor[i] > g_deriv_max_neighbor) g_deriv_max_neighbor = thread_max_neighbor[i];
		if (thread_max_pointderiv[i] > g_deriv_max_point_deriv) g_deriv_max_point_deriv = thread_max_pointderiv[i];
		if (thread_max_update[i] > g_deriv_max_update) g_deriv_max_update = thread_max_update[i];
		total_update_time += thread_update_time[i];
		total_update_count += thread_update_count[i];
		if (thread_update_min_time[i] < min_update_time) min_update_time = thread_update_min_time[i];
		total_neighbor_time += thread_neighbor_time[i];
		total_point_count += thread_point_count[i];
	}
	g_update_deriv_total_time = total_update_time;
	g_update_deriv_call_count = total_update_count;
	g_update_deriv_avg_time = total_update_count > 0 ? total_update_time / total_update_count : 0;
	g_update_deriv_max_time = g_deriv_max_update;
	g_update_deriv_min_time = min_update_time;
	
	// Store thread-local stats for printing
	g_deriv_thread_neighbor_time = thread_neighbor_time;
	g_deriv_thread_point_count = thread_point_count;

  // Ensure that the result is invariant against the summing up order
  // Now only summing over num_threads_ instead of num_points_
	auto t_accum_start = std::chrono::high_resolution_clock::now();
  for (int i = 0; i < num_threads_; i++) {
		score += scores[i];
		score_gradient += score_gradients[i];
		hessian += hessians[i];
	}
	auto t_accum_end = std::chrono::high_resolution_clock::now();
	g_deriv_accum_time = std::chrono::duration<double, std::milli>(t_accum_end - t_accum_start).count();
	
	auto t_total_end = std::chrono::high_resolution_clock::now();
	g_deriv_total_time = std::chrono::duration<double, std::milli>(t_total_end - t_first_deriv_start).count();

	return (score);
}

//////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
template<typename PointSource, typename PointTarget> void
pclomp::NormalDistributionsTransform<PointSource, PointTarget>::computeAngleDerivatives(Eigen::Matrix<double, 6, 1> &p, bool compute_hessian)
{
	// Simplified math for near 0 angles
	double cx, cy, cz, sx, sy, sz;
	if (fabs(p(3)) < 10e-5)
	{
		//p(3) = 0;
		cx = 1.0;
		sx = 0.0;
	}
	else
	{
		cx = cos(p(3));
		sx = sin(p(3));
	}
	if (fabs(p(4)) < 10e-5)
	{
		//p(4) = 0;
		cy = 1.0;
		sy = 0.0;
	}
	else
	{
		cy = cos(p(4));
		sy = sin(p(4));
	}

	if (fabs(p(5)) < 10e-5)
	{
		//p(5) = 0;
		cz = 1.0;
		sz = 0.0;
	}
	else
	{
		cz = cos(p(5));
		sz = sin(p(5));
	}

	// Precomputed angular gradiant components. Letters correspond to Equation 6.19 [Magnusson 2009]
	j_ang_a_ << (-sx * sz + cx * sy * cz), (-sx * cz - cx * sy * sz), (-cx * cy);
	j_ang_b_ << (cx * sz + sx * sy * cz), (cx * cz - sx * sy * sz), (-sx * cy);
	j_ang_c_ << (-sy * cz), sy * sz, cy;
	j_ang_d_ << sx * cy * cz, (-sx * cy * sz), sx * sy;
	j_ang_e_ << (-cx * cy * cz), cx * cy * sz, (-cx * sy);
	j_ang_f_ << (-cy * sz), (-cy * cz), 0;
	j_ang_g_ << (cx * cz - sx * sy * sz), (-cx * sz - sx * sy * cz), 0;
	j_ang_h_ << (sx * cz + cx * sy * sz), (cx * sy * cz - sx * sz), 0;

	j_ang.setZero();
	j_ang.row(0).noalias() = Eigen::Vector4f((-sx * sz + cx * sy * cz), (-sx * cz - cx * sy * sz), (-cx * cy), 0.0f);
	j_ang.row(1).noalias() = Eigen::Vector4f((cx * sz + sx * sy * cz), (cx * cz - sx * sy * sz), (-sx * cy), 0.0f);
	j_ang.row(2).noalias() = Eigen::Vector4f((-sy * cz), sy * sz, cy, 0.0f);
	j_ang.row(3).noalias() = Eigen::Vector4f(sx * cy * cz, (-sx * cy * sz), sx * sy, 0.0f);
	j_ang.row(4).noalias() = Eigen::Vector4f((-cx * cy * cz), cx * cy * sz, (-cx * sy), 0.0f);
	j_ang.row(5).noalias() = Eigen::Vector4f((-cy * sz), (-cy * cz), 0, 0.0f);
	j_ang.row(6).noalias() = Eigen::Vector4f((cx * cz - sx * sy * sz), (-cx * sz - sx * sy * cz), 0, 0.0f);
	j_ang.row(7).noalias() = Eigen::Vector4f((sx * cz + cx * sy * sz), (cx * sy * cz - sx * sz), 0, 0.0f);

	if (compute_hessian)
	{
		// Precomputed angular hessian components. Letters correspond to Equation 6.21 and numbers correspond to row index [Magnusson 2009]
		h_ang_a2_ << (-cx * sz - sx * sy * cz), (-cx * cz + sx * sy * sz), sx * cy;
		h_ang_a3_ << (-sx * sz + cx * sy * cz), (-cx * sy * sz - sx * cz), (-cx * cy);

		h_ang_b2_ << (cx * cy * cz), (-cx * cy * sz), (cx * sy);
		h_ang_b3_ << (sx * cy * cz), (-sx * cy * sz), (sx * sy);

		// The sign of 'sx * sz' in c2 is incorrect in [Magnusson 2009], and it is fixed here.
		h_ang_c2_ << (-sx * cz - cx * sy * sz), (sx * sz - cx * sy * cz), 0;
		h_ang_c3_ << (cx * cz - sx * sy * sz), (-sx * sy * cz - cx * sz), 0;

		h_ang_d1_ << (-cy * cz), (cy * sz), (-sy);
		h_ang_d2_ << (-sx * sy * cz), (sx * sy * sz), (sx * cy);
		h_ang_d3_ << (cx * sy * cz), (-cx * sy * sz), (-cx * cy);

		h_ang_e1_ << (sy * sz), (sy * cz), 0;
		h_ang_e2_ << (-sx * cy * sz), (-sx * cy * cz), 0;
		h_ang_e3_ << (cx * cy * sz), (cx * cy * cz), 0;

		h_ang_f1_ << (-cy * cz), (cy * sz), 0;
		h_ang_f2_ << (-cx * sz - sx * sy * cz), (-cx * cz + sx * sy * sz), 0;
		h_ang_f3_ << (-sx * sz + cx * sy * cz), (-cx * sy * sz - sx * cz), 0;

		h_ang.setZero();
		h_ang.row(0).noalias() = Eigen::Vector4f((-cx * sz - sx * sy * cz), (-cx * cz + sx * sy * sz), sx * cy, 0.0f);		// a2
		h_ang.row(1).noalias() = Eigen::Vector4f((-sx * sz + cx * sy * cz), (-cx * sy * sz - sx * cz), (-cx * cy), 0.0f);	// a3

		h_ang.row(2).noalias() = Eigen::Vector4f((cx * cy * cz), (-cx * cy * sz), (cx * sy), 0.0f);							// b2
		h_ang.row(3).noalias() = Eigen::Vector4f((sx * cy * cz), (-sx * cy * sz), (sx * sy), 0.0f);							// b3

		h_ang.row(4).noalias() = Eigen::Vector4f((-sx * cz - cx * sy * sz), (sx * sz - cx * sy * cz), 0, 0.0f);				// c2
		h_ang.row(5).noalias() = Eigen::Vector4f((cx * cz - sx * sy * sz), (-sx * sy * cz - cx * sz), 0, 0.0f);				// c3

		h_ang.row(6).noalias() = Eigen::Vector4f((-cy * cz), (cy * sz), (sy), 0.0f);										// d1
		h_ang.row(7).noalias() = Eigen::Vector4f((-sx * sy * cz), (sx * sy * sz), (sx * cy), 0.0f);							// d2
		h_ang.row(8).noalias() = Eigen::Vector4f((cx * sy * cz), (-cx * sy * sz), (-cx * cy), 0.0f);						// d3

		h_ang.row(9).noalias() = Eigen::Vector4f((sy * sz), (sy * cz), 0, 0.0f);											// e1
		h_ang.row(10).noalias() = Eigen::Vector4f ((-sx * cy * sz), (-sx * cy * cz), 0, 0.0f);								// e2
		h_ang.row(11).noalias() = Eigen::Vector4f ((cx * cy * sz), (cx * cy * cz), 0, 0.0f);								// e3

		h_ang.row(12).noalias() = Eigen::Vector4f ((-cy * cz), (cy * sz), 0, 0.0f);											// f1
		h_ang.row(13).noalias() = Eigen::Vector4f ((-cx * sz - sx * sy * cz), (-cx * cz + sx * sy * sz), 0, 0.0f);			// f2
		h_ang.row(14).noalias() = Eigen::Vector4f ((-sx * sz + cx * sy * cz), (-cx * sy * sz - sx * cz), 0, 0.0f);			// f3
	}
}

//////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
template<typename PointSource, typename PointTarget> void
pclomp::NormalDistributionsTransform<PointSource, PointTarget>::computePointDerivatives(Eigen::Vector3d &x, Eigen::Matrix<float, 4, 6>& point_gradient_, Eigen::Matrix<float, 24, 6>& point_hessian_, bool compute_hessian) const
{
	Eigen::Vector4f x4(x[0], x[1], x[2], 0.0f);

	// Calculate first derivative of Transformation Equation 6.17 w.r.t. transform vector p.
	// Derivative w.r.t. ith element of transform vector corresponds to column i, Equation 6.18 and 6.19 [Magnusson 2009]
	Eigen::Matrix<float, 8, 1> x_j_ang = j_ang * x4;

	point_gradient_(1, 3) = x_j_ang[0];
	point_gradient_(2, 3) = x_j_ang[1];
	point_gradient_(0, 4) = x_j_ang[2];
	point_gradient_(1, 4) = x_j_ang[3];
	point_gradient_(2, 4) = x_j_ang[4];
	point_gradient_(0, 5) = x_j_ang[5];
	point_gradient_(1, 5) = x_j_ang[6];
	point_gradient_(2, 5) = x_j_ang[7];

	if (compute_hessian)
	{
		Eigen::Matrix<float, 16, 1> x_h_ang = h_ang * x4;

		// Vectors from Equation 6.21 [Magnusson 2009]
		Eigen::Vector4f a (0, x_h_ang[0], x_h_ang[1], 0.0f);
		Eigen::Vector4f b (0, x_h_ang[2], x_h_ang[3], 0.0f);
		Eigen::Vector4f c (0, x_h_ang[4], x_h_ang[5], 0.0f);
		Eigen::Vector4f d (x_h_ang[6], x_h_ang[7], x_h_ang[8], 0.0f);
		Eigen::Vector4f e (x_h_ang[9], x_h_ang[10], x_h_ang[11], 0.0f);
		Eigen::Vector4f f (x_h_ang[12], x_h_ang[13], x_h_ang[14], 0.0f);

		// Calculate second derivative of Transformation Equation 6.17 w.r.t. transform vector p.
		// Derivative w.r.t. ith and jth elements of transform vector corresponds to the 3x1 block matrix starting at (3i,j), Equation 6.20 and 6.21 [Magnusson 2009]
		point_hessian_.block<4, 1>((9/3)*4, 3) = a;
		point_hessian_.block<4, 1>((12/3)*4, 3) = b;
		point_hessian_.block<4, 1>((15/3)*4, 3) = c;
		point_hessian_.block<4, 1>((9/3)*4, 4) = b;
		point_hessian_.block<4, 1>((12/3)*4, 4) = d;
		point_hessian_.block<4, 1>((15/3)*4, 4) = e;
		point_hessian_.block<4, 1>((9/3)*4, 5) = c;
		point_hessian_.block<4, 1>((12/3)*4, 5) = e;
		point_hessian_.block<4, 1>((15/3)*4, 5) = f;
	}
}

//////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
template<typename PointSource, typename PointTarget> void
pclomp::NormalDistributionsTransform<PointSource, PointTarget>::computePointDerivatives(Eigen::Vector3d &x, Eigen::Matrix<double, 3, 6>& point_gradient_, Eigen::Matrix<double, 18, 6>& point_hessian_, bool compute_hessian) const
{
	// Calculate first derivative of Transformation Equation 6.17 w.r.t. transform vector p.
	// Derivative w.r.t. ith element of transform vector corresponds to column i, Equation 6.18 and 6.19 [Magnusson 2009]
	point_gradient_(1, 3) = x.dot(j_ang_a_);
	point_gradient_(2, 3) = x.dot(j_ang_b_);
	point_gradient_(0, 4) = x.dot(j_ang_c_);
	point_gradient_(1, 4) = x.dot(j_ang_d_);
	point_gradient_(2, 4) = x.dot(j_ang_e_);
	point_gradient_(0, 5) = x.dot(j_ang_f_);
	point_gradient_(1, 5) = x.dot(j_ang_g_);
	point_gradient_(2, 5) = x.dot(j_ang_h_);

	if (compute_hessian)
	{
		// Vectors from Equation 6.21 [Magnusson 2009]
		Eigen::Vector3d a, b, c, d, e, f;

		a << 0, x.dot(h_ang_a2_), x.dot(h_ang_a3_);
		b << 0, x.dot(h_ang_b2_), x.dot(h_ang_b3_);
		c << 0, x.dot(h_ang_c2_), x.dot(h_ang_c3_);
		d << x.dot(h_ang_d1_), x.dot(h_ang_d2_), x.dot(h_ang_d3_);
		e << x.dot(h_ang_e1_), x.dot(h_ang_e2_), x.dot(h_ang_e3_);
		f << x.dot(h_ang_f1_), x.dot(h_ang_f2_), x.dot(h_ang_f3_);

		// Calculate second derivative of Transformation Equation 6.17 w.r.t. transform vector p.
		// Derivative w.r.t. ith and jth elements of transform vector corresponds to the 3x1 block matrix starting at (3i,j), Equation 6.20 and 6.21 [Magnusson 2009]
		point_hessian_.block<3, 1>(9, 3) = a;
		point_hessian_.block<3, 1>(12, 3) = b;
		point_hessian_.block<3, 1>(15, 3) = c;
		point_hessian_.block<3, 1>(9, 4) = b;
		point_hessian_.block<3, 1>(12, 4) = d;
		point_hessian_.block<3, 1>(15, 4) = e;
		point_hessian_.block<3, 1>(9, 5) = c;
		point_hessian_.block<3, 1>(12, 5) = e;
		point_hessian_.block<3, 1>(15, 5) = f;
	}
}

//////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
template<typename PointSource, typename PointTarget> double
pclomp::NormalDistributionsTransform<PointSource, PointTarget>::updateDerivatives(Eigen::Matrix<double, 6, 1> &score_gradient,
	Eigen::Matrix<double, 6, 6> &hessian,
	const Eigen::Matrix<float, 4, 6> &point_gradient4,
	const Eigen::Matrix<float, 24, 6> &point_hessian_,
	const Eigen::Vector3d &x_trans, const Eigen::Matrix3d &c_inv,
	bool compute_hessian) const
{
	Eigen::Matrix<float, 1, 4> x_trans4( x_trans[0], x_trans[1], x_trans[2], 0.0f );
	Eigen::Matrix4f c_inv4 = Eigen::Matrix4f::Zero();
	c_inv4.topLeftCorner(3, 3) = c_inv.cast<float>();

	float gauss_d2 = gauss_d2_;

	// e^(-d_2/2 * (x_k - mu_k)^T Sigma_k^-1 (x_k - mu_k)) Equation 6.9 [Magnusson 2009]
	float e_x_cov_x = exp(-gauss_d2 * x_trans4.dot(x_trans4 * c_inv4) * 0.5f);
	// Calculate probability of transformed points existence, Equation 6.9 [Magnusson 2009]
	float score_inc = -gauss_d1_ * e_x_cov_x;

	e_x_cov_x = gauss_d2 * e_x_cov_x;

	// Error checking for invalid values.
	if (e_x_cov_x > 1 || e_x_cov_x < 0 || e_x_cov_x != e_x_cov_x)
		return (0);

	// Reusable portion of Equation 6.12 and 6.13 [Magnusson 2009]
	e_x_cov_x *= gauss_d1_;

	Eigen::Matrix<float, 4, 6> c_inv4_x_point_gradient4 = c_inv4 * point_gradient4;
	Eigen::Matrix<float, 6, 1> x_trans4_dot_c_inv4_x_point_gradient4 = x_trans4 * c_inv4_x_point_gradient4;

	score_gradient.noalias() += (e_x_cov_x * x_trans4_dot_c_inv4_x_point_gradient4).cast<double>();

	if (compute_hessian) {
		// Optimized Hessian calculation using symmetry of point_hessian_
		// point_hessian_ has the property: block<4,1>(j*4, i) == block<4,1>(i*4, j) for i,j in {3,4,5}
		// This allows computing only 21 unique h[i][j] terms instead of 36
		// Precompute common subexpressions for O3 optimization
		const Eigen::Matrix<float, 1, 4> x_trans4_x_c_inv4 = x_trans4 * c_inv4;
		const Eigen::Matrix<float, 6, 6> pg_cinv_pg = point_gradient4.transpose() * c_inv4_x_point_gradient4;
		const Eigen::Matrix<float, 6, 1>& grad_term = x_trans4_dot_c_inv4_x_point_gradient4;
		const float e = e_x_cov_x;
		const float g2 = gauss_d2;
		const float neg_g2_e = -g2 * e;
		const float inv_g2 = 1.0f / g2;
		
		// Precompute hessian block terms - only 21 unique terms (upper triangular)
		// h[i][j] = x_trans4_x_c_inv4 * point_hessian_.block<4,1>(i*4, j)
		// For translation components (i,j < 3), point_hessian_ is zero
		// So h00=h01=h02=h10=h11=h12=h20=h21=h22 = 0
		
		// Only compute non-zero terms (i>=3 or j>=3)
		// Column 3 (rotation x) - rows 0,1,2,3,4,5
		const float h03 = x_trans4_x_c_inv4(0)*point_hessian_(0,3) + x_trans4_x_c_inv4(1)*point_hessian_(4,3) + x_trans4_x_c_inv4(2)*point_hessian_(8,3) + x_trans4_x_c_inv4(3)*point_hessian_(12,3);
		const float h04 = x_trans4_x_c_inv4(0)*point_hessian_(0,4) + x_trans4_x_c_inv4(1)*point_hessian_(4,4) + x_trans4_x_c_inv4(2)*point_hessian_(8,4) + x_trans4_x_c_inv4(3)*point_hessian_(12,4);
		const float h05 = x_trans4_x_c_inv4(0)*point_hessian_(0,5) + x_trans4_x_c_inv4(1)*point_hessian_(4,5) + x_trans4_x_c_inv4(2)*point_hessian_(8,5) + x_trans4_x_c_inv4(3)*point_hessian_(12,5);
		
		// Column 4 (rotation y) - rows 1,2,3,4,5 (h04 already computed above)
		const float h13 = x_trans4_x_c_inv4(0)*point_hessian_(4,3) + x_trans4_x_c_inv4(1)*point_hessian_(8,3) + x_trans4_x_c_inv4(2)*point_hessian_(12,3) + x_trans4_x_c_inv4(3)*point_hessian_(16,3);
		const float h14 = x_trans4_x_c_inv4(0)*point_hessian_(4,4) + x_trans4_x_c_inv4(1)*point_hessian_(8,4) + x_trans4_x_c_inv4(2)*point_hessian_(12,4) + x_trans4_x_c_inv4(3)*point_hessian_(16,4);
		const float h15 = x_trans4_x_c_inv4(0)*point_hessian_(4,5) + x_trans4_x_c_inv4(1)*point_hessian_(8,5) + x_trans4_x_c_inv4(2)*point_hessian_(12,5) + x_trans4_x_c_inv4(3)*point_hessian_(16,5);
		
		// Column 5 (rotation z) - rows 2,3,4,5 (h05, h15 already computed)
		const float h23 = x_trans4_x_c_inv4(0)*point_hessian_(8,3) + x_trans4_x_c_inv4(1)*point_hessian_(12,3) + x_trans4_x_c_inv4(2)*point_hessian_(16,3) + x_trans4_x_c_inv4(3)*point_hessian_(20,3);
		const float h24 = x_trans4_x_c_inv4(0)*point_hessian_(8,4) + x_trans4_x_c_inv4(1)*point_hessian_(12,4) + x_trans4_x_c_inv4(2)*point_hessian_(16,4) + x_trans4_x_c_inv4(3)*point_hessian_(20,4);
		const float h25 = x_trans4_x_c_inv4(0)*point_hessian_(8,5) + x_trans4_x_c_inv4(1)*point_hessian_(12,5) + x_trans4_x_c_inv4(2)*point_hessian_(16,5) + x_trans4_x_c_inv4(3)*point_hessian_(20,5);
		
		// Rotation-Rotation block (3x3 symmetric due to point_hessian_ symmetry)
		// h34 = h43, h35 = h53, h45 = h54 due to point_hessian_ symmetry
		// point_hessian_ is 24x6, valid row indices: 0-23
		const float h33 = x_trans4_x_c_inv4(0)*point_hessian_(12,3) + x_trans4_x_c_inv4(1)*point_hessian_(13,3) + x_trans4_x_c_inv4(2)*point_hessian_(14,3) + x_trans4_x_c_inv4(3)*point_hessian_(15,3);
		const float h34 = x_trans4_x_c_inv4(0)*point_hessian_(12,4) + x_trans4_x_c_inv4(1)*point_hessian_(13,4) + x_trans4_x_c_inv4(2)*point_hessian_(14,4) + x_trans4_x_c_inv4(3)*point_hessian_(15,4);
		const float h35 = x_trans4_x_c_inv4(0)*point_hessian_(12,5) + x_trans4_x_c_inv4(1)*point_hessian_(13,5) + x_trans4_x_c_inv4(2)*point_hessian_(14,5) + x_trans4_x_c_inv4(3)*point_hessian_(15,5);
		const float h44 = x_trans4_x_c_inv4(0)*point_hessian_(16,4) + x_trans4_x_c_inv4(1)*point_hessian_(17,4) + x_trans4_x_c_inv4(2)*point_hessian_(18,4) + x_trans4_x_c_inv4(3)*point_hessian_(19,4);
		const float h45 = x_trans4_x_c_inv4(0)*point_hessian_(16,5) + x_trans4_x_c_inv4(1)*point_hessian_(17,5) + x_trans4_x_c_inv4(2)*point_hessian_(18,5) + x_trans4_x_c_inv4(3)*point_hessian_(19,5);
		const float h55 = x_trans4_x_c_inv4(0)*point_hessian_(20,5) + x_trans4_x_c_inv4(1)*point_hessian_(21,5) + x_trans4_x_c_inv4(2)*point_hessian_(22,5) + x_trans4_x_c_inv4(3)*point_hessian_(23,5);
		
		// Common gradient term products
		const float gt0_gt0 = grad_term(0) * grad_term(0);
		const float gt1_gt1 = grad_term(1) * grad_term(1);
		const float gt2_gt2 = grad_term(2) * grad_term(2);
		const float gt3_gt3 = grad_term(3) * grad_term(3);
		const float gt4_gt4 = grad_term(4) * grad_term(4);
		const float gt5_gt5 = grad_term(5) * grad_term(5);
		
		const float gt0_gt1 = grad_term(0) * grad_term(1);
		const float gt0_gt2 = grad_term(0) * grad_term(2);
		const float gt0_gt3 = grad_term(0) * grad_term(3);
		const float gt0_gt4 = grad_term(0) * grad_term(4);
		const float gt0_gt5 = grad_term(0) * grad_term(5);
		const float gt1_gt2 = grad_term(1) * grad_term(2);
		const float gt1_gt3 = grad_term(1) * grad_term(3);
		const float gt1_gt4 = grad_term(1) * grad_term(4);
		const float gt1_gt5 = grad_term(1) * grad_term(5);
		const float gt2_gt3 = grad_term(2) * grad_term(3);
		const float gt2_gt4 = grad_term(2) * grad_term(4);
		const float gt2_gt5 = grad_term(2) * grad_term(5);
		const float gt3_gt4 = grad_term(3) * grad_term(4);
		const float gt3_gt5 = grad_term(3) * grad_term(5);
		const float gt4_gt5 = grad_term(4) * grad_term(5);
		
		// Precompute gradient scaling factor
		const float grad_scale = neg_g2_e * inv_g2;
		const float two_e = 2.0f * e;
		
		// Diagonal elements (6 elements) - translation part has no h term
		hessian(0,0) += e * (grad_scale * gt0_gt0 + pg_cinv_pg(0,0));  // h00 = 0
		hessian(1,1) += e * (grad_scale * gt1_gt1 + pg_cinv_pg(1,1));  // h11 = 0
		hessian(2,2) += e * (grad_scale * gt2_gt2 + pg_cinv_pg(2,2));  // h22 = 0
		hessian(3,3) += e * (grad_scale * gt3_gt3 + two_e * h33 + pg_cinv_pg(3,3));
		hessian(4,4) += e * (grad_scale * gt4_gt4 + two_e * h44 + pg_cinv_pg(4,4));
		hessian(5,5) += e * (grad_scale * gt5_gt5 + two_e * h55 + pg_cinv_pg(5,5));
		
		// Off-diagonal elements (15 elements), symmetric copy
		// Translation-Translation (h = 0)
		float v01 = e * (grad_scale * gt0_gt1 + pg_cinv_pg(1,0)); hessian(0,1) += v01; hessian(1,0) += v01;
		float v02 = e * (grad_scale * gt0_gt2 + pg_cinv_pg(2,0)); hessian(0,2) += v02; hessian(2,0) += v02;
		float v12 = e * (grad_scale * gt1_gt2 + pg_cinv_pg(2,1)); hessian(1,2) += v12; hessian(2,1) += v12;
		
		// Translation-Rotation
		float v03 = e * (grad_scale * gt0_gt3 + h03 + pg_cinv_pg(3,0)); hessian(0,3) += v03; hessian(3,0) += v03;
		float v04 = e * (grad_scale * gt0_gt4 + h04 + pg_cinv_pg(4,0)); hessian(0,4) += v04; hessian(4,0) += v04;
		float v05 = e * (grad_scale * gt0_gt5 + h05 + pg_cinv_pg(5,0)); hessian(0,5) += v05; hessian(5,0) += v05;
		
		float v13 = e * (grad_scale * gt1_gt3 + h13 + pg_cinv_pg(3,1)); hessian(1,3) += v13; hessian(3,1) += v13;
		float v14 = e * (grad_scale * gt1_gt4 + h14 + pg_cinv_pg(4,1)); hessian(1,4) += v14; hessian(4,1) += v14;
		float v15 = e * (grad_scale * gt1_gt5 + h15 + pg_cinv_pg(5,1)); hessian(1,5) += v15; hessian(5,1) += v15;
		
		float v23 = e * (grad_scale * gt2_gt3 + h23 + pg_cinv_pg(3,2)); hessian(2,3) += v23; hessian(3,2) += v23;
		float v24 = e * (grad_scale * gt2_gt4 + h24 + pg_cinv_pg(4,2)); hessian(2,4) += v24; hessian(4,2) += v24;
		float v25 = e * (grad_scale * gt2_gt5 + h25 + pg_cinv_pg(5,2)); hessian(2,5) += v25; hessian(5,2) += v25;
		
		// Rotation-Rotation (using symmetry: h34=h43, h35=h53, h45=h54)
		float v34 = e * (grad_scale * gt3_gt4 + h34 + pg_cinv_pg(4,3)); hessian(3,4) += v34; hessian(4,3) += v34;
		float v35 = e * (grad_scale * gt3_gt5 + h35 + pg_cinv_pg(5,3)); hessian(3,5) += v35; hessian(5,3) += v35;
		float v45 = e * (grad_scale * gt4_gt5 + h45 + pg_cinv_pg(5,4)); hessian(4,5) += v45; hessian(5,4) += v45;
	}

	return (score_inc);
}

//////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
template<typename PointSource, typename PointTarget> void
pclomp::NormalDistributionsTransform<PointSource, PointTarget>::computeHessian (Eigen::Matrix<double, 6, 6> &hessian,
                                                                             PointCloudSource &trans_cloud, Eigen::Matrix<double, 6, 1> &)
{
  hessian.setZero ();

  // Precompute Angular Derivatives unnecessary because only used after regular derivative calculation

 // Thread-local storage to avoid race conditions and frequent memory allocations
  std::vector<Eigen::Matrix<double, 6, 6>, Eigen::aligned_allocator<Eigen::Matrix<double, 6, 6>>> hessians(num_threads_, Eigen::Matrix<double, 6, 6>::Zero());
  std::vector<std::vector<TargetGridLeafConstPtr>> neighborhoods(num_threads_);


  // Update hessian for each point, line 17 in Algorithm 2 [Magnusson 2009]
  #pragma omp parallel for num_threads(num_threads_) schedule(guided, 8)
  for (int idx = 0; idx < static_cast<int>(input_->points.size ()); idx++)
  {
    int tid = omp_get_thread_num();
    PointSource x_trans_pt = trans_cloud.points[idx];
    PointSource x_pt = input_->points[idx];
    Eigen::Vector3d x = Eigen::Vector3d (x_pt.x, x_pt.y, x_pt.z);

    // Initialize Point Gradient and Hessian (Thread-local)
    Eigen::Matrix<double, 3, 6> point_gradient_;
    Eigen::Matrix<double, 18, 6> point_hessian_;
    point_gradient_.setZero();
    point_gradient_.block<3, 3>(0, 0).setIdentity();
    point_hessian_.setZero();

    // Compute derivative of transform function w.r.t. transform vector, J_E and H_E in Equations 6.18 and 6.20 [Magnusson 2009]
    // Moved outside the neighborhood loop to avoid redundant calculations
    computePointDerivatives (x, point_gradient_, point_hessian_);

    // Find neighbors (Radius search has been experimentally faster than direct neighbor checking.
    // Use thread-local vector to avoid allocation inside loop
    auto& neighborhood = neighborhoods[tid];
    target_cells_.getNeighborhoodAtPoint7(x_trans_pt, neighborhood);

    for (const auto& cell : neighborhood)
    {
     
      {
        Eigen::Vector3d x_trans = Eigen::Vector3d (x_trans_pt.x, x_trans_pt.y, x_trans_pt.z);

        // Denorm point, x_k' in Equations 6.12 and 6.13 [Magnusson 2009]
        x_trans -= cell->getMean ();
        // Uses precomputed covariance for speed.
         Eigen::Matrix3d c_inv = cell->getInverseCov ();

        // Update hessian, lines 21 in Algorithm 2, according to Equations 6.10, 6.12 and 6.13, respectively [Magnusson 2009]
        updateHessian (hessians[tid], point_gradient_, point_hessian_, x_trans, c_inv);
      }
    }
  }

    // Accumulate results from all threads
  for (int i = 0; i < num_threads_; i++) {
    hessian += hessians[i];
  }
}

// template<typename PointSource, typename PointTarget> void
// pclomp::NormalDistributionsTransform<PointSource, PointTarget>::computeHessian (Eigen::Matrix<double, 6, 6> &hessian,
//                                                                              PointCloudSource &trans_cloud, Eigen::Matrix<double, 6, 1> &)
// {
//   // Original Point and Transformed Point
//   PointSource x_pt, x_trans_pt;
//   // Original Point and Transformed Point (for math)
//   Eigen::Vector3d x, x_trans;
//   // Occupied Voxel
//   TargetGridLeafConstPtr cell;
//   // Inverse Covariance of Occupied Voxel
//   Eigen::Matrix3d c_inv;

//   // Initialize Point Gradient and Hessian
//   Eigen::Matrix<double, 3, 6> point_gradient_;
//   Eigen::Matrix<double, 18, 6> point_hessian_;
//   point_gradient_.setZero();
//   point_gradient_.block<3, 3>(0, 0).setIdentity();
//   point_hessian_.setZero();

//   hessian.setZero ();

//   // Precompute Angular Derivatives unnecessary because only used after regular derivative calculation

//   // Update hessian for each point, line 17 in Algorithm 2 [Magnusson 2009]
//   for (size_t idx = 0; idx < input_->points.size (); idx++)
//   {
//     x_trans_pt = trans_cloud.points[idx];
//     x_pt = input_->points[idx];
//     x = Eigen::Vector3d (x_pt.x, x_pt.y, x_pt.z);

//     // Compute derivative of transform function w.r.t. transform vector, J_E and H_E in Equations 6.18 and 6.20 [Magnusson 2009]
//     // Moved outside the neighborhood loop to avoid redundant calculations
//     computePointDerivatives (x, point_gradient_, point_hessian_);

//     // Find neighbors (Radius search has been experimentally faster than direct neighbor checking.
//     std::vector<TargetGridLeafConstPtr> neighborhood;
//     std::vector<float> distances;
// 		// switch (search_method) {
// 		// case KDTREE:
// 		// 	target_cells_.radiusSearch(x_trans_pt, resolution_, neighborhood, distances);
// 		// 	break;
// 		// case DIRECT26:
// 		// 	target_cells_.getNeighborhoodAtPoint(x_trans_pt, neighborhood);
// 		// 	break;
// 		// default:
// 		// case DIRECT7:
// 		// 	target_cells_.getNeighborhoodAtPoint7(x_trans_pt, neighborhood);
// 		// 	break;
// 		// case DIRECT1:
// 		// 	target_cells_.getNeighborhoodAtPoint1(x_trans_pt, neighborhood);
// 		// 	break;
// 		// }
//     	target_cells_.getNeighborhoodAtPoint7(x_trans_pt, neighborhood);


//     for (typename std::vector<TargetGridLeafConstPtr>::iterator neighborhood_it = neighborhood.begin (); neighborhood_it != neighborhood.end (); neighborhood_it++)
//     {
//       cell = *neighborhood_it;

//       {
//         x_trans = Eigen::Vector3d (x_trans_pt.x, x_trans_pt.y, x_trans_pt.z);

//         // Denorm point, x_k' in Equations 6.12 and 6.13 [Magnusson 2009]
//         x_trans -= cell->getMean ();
//         // Uses precomputed covariance for speed.
//         c_inv = cell->getInverseCov ();

//         // Update hessian, lines 21 in Algorithm 2, according to Equations 6.10, 6.12 and 6.13, respectively [Magnusson 2009]
//         updateHessian (hessian, point_gradient_, point_hessian_, x_trans, c_inv);
//       }
//     }
//   }
// }



//////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
template<typename PointSource, typename PointTarget> void
pclomp::NormalDistributionsTransform<PointSource, PointTarget>::updateHessian (Eigen::Matrix<double, 6, 6> &hessian,
	const Eigen::Matrix<double, 3, 6> &point_gradient_,
	const Eigen::Matrix<double, 18, 6> &point_hessian_,
	const Eigen::Vector3d &x_trans,
	const Eigen::Matrix3d &c_inv) const
{
  Eigen::Vector3d cov_dxd_pi;
  // e^(-d_2/2 * (x_k - mu_k)^T Sigma_k^-1 (x_k - mu_k)) Equation 6.9 [Magnusson 2009]
  double e_x_cov_x = gauss_d2_ * exp (-gauss_d2_ * x_trans.dot (c_inv * x_trans) / 2);

  // Error checking for invalid values.
  if (e_x_cov_x > 1 || e_x_cov_x < 0 || e_x_cov_x != e_x_cov_x)
    return;

  // Reusable portion of Equation 6.12 and 6.13 [Magnusson 2009]
  e_x_cov_x *= gauss_d1_;

  for (int i = 0; i < 6; i++)
  {
    // Sigma_k^-1 d(T(x,p))/dpi, Reusable portion of Equation 6.12 and 6.13 [Magnusson 2009]
    cov_dxd_pi = c_inv * point_gradient_.col (i);

    for (int j = 0; j < hessian.cols (); j++)
    {
      // Update hessian, Equation 6.13 [Magnusson 2009]
      hessian (i, j) += e_x_cov_x * (-gauss_d2_ * x_trans.dot (cov_dxd_pi) * x_trans.dot (c_inv * point_gradient_.col (j)) +
                                  x_trans.dot (c_inv * point_hessian_.block<3, 1>(3 * i, j)) +
                                  point_gradient_.col (j).dot (cov_dxd_pi) );
    }
  }

}

//////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
template<typename PointSource, typename PointTarget> bool
pclomp::NormalDistributionsTransform<PointSource, PointTarget>::updateIntervalMT (double &a_l, double &f_l, double &g_l,
                                                                               double &a_u, double &f_u, double &g_u,
                                                                               double a_t, double f_t, double g_t)
{
  // Case U1 in Update Algorithm and Case a in Modified Update Algorithm [More, Thuente 1994]
  if (f_t > f_l)
  {
    a_u = a_t;
    f_u = f_t;
    g_u = g_t;
    return (false);
  }
  // Case U2 in Update Algorithm and Case b in Modified Update Algorithm [More, Thuente 1994]
  else
  if (g_t * (a_l - a_t) > 0)
  {
    a_l = a_t;
    f_l = f_t;
    g_l = g_t;
    return (false);
  }
  // Case U3 in Update Algorithm and Case c in Modified Update Algorithm [More, Thuente 1994]
  else
  if (g_t * (a_l - a_t) < 0)
  {
    a_u = a_l;
    f_u = f_l;
    g_u = g_l;

    a_l = a_t;
    f_l = f_t;
    g_l = g_t;
    return (false);
  }
  // Interval Converged
  else
    return (true);
}

//////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
template<typename PointSource, typename PointTarget> double
pclomp::NormalDistributionsTransform<PointSource, PointTarget>::trialValueSelectionMT (double a_l, double f_l, double g_l,
                                                                                    double a_u, double f_u, double g_u,
                                                                                    double a_t, double f_t, double g_t)
{
  // Case 1 in Trial Value Selection [More, Thuente 1994]
  if (f_t > f_l)
  {
    // Calculate the minimizer of the cubic that interpolates f_l, f_t, g_l and g_t
    // Equation 2.4.52 [Sun, Yuan 2006]
    double z = 3 * (f_t - f_l) / (a_t - a_l) - g_t - g_l;
    double w = std::sqrt (z * z - g_t * g_l);
    // Equation 2.4.56 [Sun, Yuan 2006]
    double a_c = a_l + (a_t - a_l) * (w - g_l - z) / (g_t - g_l + 2 * w);

    // Calculate the minimizer of the quadratic that interpolates f_l, f_t and g_l
    // Equation 2.4.2 [Sun, Yuan 2006]
    double a_q = a_l - 0.5 * (a_l - a_t) * g_l / (g_l - (f_l - f_t) / (a_l - a_t));

    if (std::fabs (a_c - a_l) < std::fabs (a_q - a_l))
      return (a_c);
    else
      return (0.5 * (a_q + a_c));
  }
  // Case 2 in Trial Value Selection [More, Thuente 1994]
  else
  if (g_t * g_l < 0)
  {
    // Calculate the minimizer of the cubic that interpolates f_l, f_t, g_l and g_t
    // Equation 2.4.52 [Sun, Yuan 2006]
    double z = 3 * (f_t - f_l) / (a_t - a_l) - g_t - g_l;
    double w = std::sqrt (z * z - g_t * g_l);
    // Equation 2.4.56 [Sun, Yuan 2006]
    double a_c = a_l + (a_t - a_l) * (w - g_l - z) / (g_t - g_l + 2 * w);

    // Calculate the minimizer of the quadratic that interpolates f_l, g_l and g_t
    // Equation 2.4.5 [Sun, Yuan 2006]
    double a_s = a_l - (a_l - a_t) / (g_l - g_t) * g_l;

    if (std::fabs (a_c - a_t) >= std::fabs (a_s - a_t))
      return (a_c);
    else
      return (a_s);
  }
  // Case 3 in Trial Value Selection [More, Thuente 1994]
  else
  if (std::fabs (g_t) <= std::fabs (g_l))
  {
    // Calculate the minimizer of the cubic that interpolates f_l, f_t, g_l and g_t
    // Equation 2.4.52 [Sun, Yuan 2006]
    double z = 3 * (f_t - f_l) / (a_t - a_l) - g_t - g_l;
    double w = std::sqrt (z * z - g_t * g_l);
    double a_c = a_l + (a_t - a_l) * (w - g_l - z) / (g_t - g_l + 2 * w);

    // Calculate the minimizer of the quadratic that interpolates g_l and g_t
    // Equation 2.4.5 [Sun, Yuan 2006]
    double a_s = a_l - (a_l - a_t) / (g_l - g_t) * g_l;

    double a_t_next;

    if (std::fabs (a_c - a_t) < std::fabs (a_s - a_t))
      a_t_next = a_c;
    else
      a_t_next = a_s;

    if (a_t > a_l)
      return (std::min (a_t + 0.66 * (a_u - a_t), a_t_next));
    else
      return (std::max (a_t + 0.66 * (a_u - a_t), a_t_next));
  }
  // Case 4 in Trial Value Selection [More, Thuente 1994]
  else
  {
    // Calculate the minimizer of the cubic that interpolates f_u, f_t, g_u and g_t
    // Equation 2.4.52 [Sun, Yuan 2006]
    double z = 3 * (f_t - f_u) / (a_t - a_u) - g_t - g_u;
    double w = std::sqrt (z * z - g_t * g_u);
    // Equation 2.4.56 [Sun, Yuan 2006]
    return (a_u + (a_t - a_u) * (w - g_u - z) / (g_t - g_u + 2 * w));
  }
}

//////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
template<typename PointSource, typename PointTarget> double
pclomp::NormalDistributionsTransform<PointSource, PointTarget>::computeStepLengthMT (const Eigen::Matrix<double, 6, 1> &x, Eigen::Matrix<double, 6, 1> &step_dir, double step_init, double step_max,
                                                                                  double step_min, double &score, Eigen::Matrix<double, 6, 1> &score_gradient, Eigen::Matrix<double, 6, 6> &hessian,
                                                                                  PointCloudSource &trans_cloud)
{
  // Reset local timing stats
  g_step_aux_local_time = 0;
  g_step_matrix_build_local_time = 0;
  g_step_point_transform_local_time = 0;
  g_step_first_deriv_local_time = 0;
  g_step_trial_time = 0;
  g_step_matrix_build_loop_time = 0;
  g_step_point_transform_loop_time = 0;
  g_step_derivatives_time = 0;
  g_step_interval_time = 0;
  g_step_hessian_time = 0;

  auto t_step_start = std::chrono::high_resolution_clock::now();
  
  // Set the value of phi(0), Equation 1.3 [More, Thuente 1994]
  double phi_0 = -score;
  // Set the value of phi'(0), Equation 1.3 [More, Thuente 1994]
  double d_phi_0 = -(score_gradient.dot (step_dir));

  Eigen::Matrix<double, 6, 1>  x_t;

  if (d_phi_0 >= 0)
  {
    // Not a decent direction
    if (d_phi_0 == 0)
      return 0;
    else
    {
      // Reverse step direction and calculate optimal step.
      d_phi_0 *= -1;
      step_dir *= -1;

    }
  }

  // The Search Algorithm for T(mu) [More, Thuente 1994]

  int max_step_iterations = 10;
  int step_iterations = 0;

  // Sufficient decrease constant, Equation 1.1 [More, Thuete 1994]
  double mu = 1.e-4;
  // Curvature condition constant, Equation 1.2 [More, Thuete 1994]
  double nu = 0.9;

  // Initial endpoints of Interval I,
  double a_l = 0, a_u = 0;

  // Auxiliary function psi is used until I is determined ot be a closed interval, Equation 2.1 [More, Thuente 1994]
  auto t_aux_start = std::chrono::high_resolution_clock::now();
  double f_l = auxiliaryFunction_PsiMT (a_l, phi_0, phi_0, d_phi_0, mu);
  double g_l = auxiliaryFunction_dPsiMT (d_phi_0, d_phi_0, mu);

  double f_u = auxiliaryFunction_PsiMT (a_u, phi_0, phi_0, d_phi_0, mu);
  double g_u = auxiliaryFunction_dPsiMT (d_phi_0, d_phi_0, mu);
  auto t_aux_end = std::chrono::high_resolution_clock::now();
  g_step_aux_local_time = std::chrono::duration<double, std::milli>(t_aux_end - t_aux_start).count();

  // Check used to allow More-Thuente step length calculation to be skipped by making step_min == step_max
  bool interval_converged = (step_max - step_min) < 0, open_interval = true;

  double a_t = step_init;
  a_t = std::min (a_t, step_max);
  a_t = std::max (a_t, step_min);

  x_t = x + step_dir * a_t;

  final_transformation_ = (Eigen::Translation<float, 3>(static_cast<float> (x_t (0)), static_cast<float> (x_t (1)), static_cast<float> (x_t (2))) *
                           Eigen::AngleAxis<float> (static_cast<float> (x_t (3)), Eigen::Vector3f::UnitX ()) *
                           Eigen::AngleAxis<float> (static_cast<float> (x_t (4)), Eigen::Vector3f::UnitY ()) *
                           Eigen::AngleAxis<float> (static_cast<float> (x_t (5)), Eigen::Vector3f::UnitZ ())).matrix ();

  // New transformed point cloud
  auto t_transform_start = std::chrono::high_resolution_clock::now();
  transformPointCloud (*input_, trans_cloud, final_transformation_);
  auto t_transform_end = std::chrono::high_resolution_clock::now();
  g_step_point_transform_local_time = std::chrono::duration<double, std::milli>(t_transform_end - t_transform_start).count();

  // Updates score, gradient and hessian.  Hessian calculation is unnecessary but testing showed that most step calculations use the
  // initial step suggestion and recalculation the reusable portions of the hessian would intail more computation time.
  auto t_first_deriv_start = std::chrono::high_resolution_clock::now();
  score = computeDerivatives (score_gradient, hessian, trans_cloud, x_t, true);
  auto t_first_deriv_end = std::chrono::high_resolution_clock::now();
  g_step_first_deriv_local_time = std::chrono::duration<double, std::milli>(t_first_deriv_end - t_first_deriv_start).count();

  // Calculate phi(alpha_t)
  double phi_t = -score;
  // Calculate phi'(alpha_t)
  double d_phi_t = -(score_gradient.dot (step_dir));

  // Calculate psi(alpha_t)
  double psi_t = auxiliaryFunction_PsiMT (a_t, phi_t, phi_0, d_phi_0, mu);
  // Calculate psi'(alpha_t)
  double d_psi_t = auxiliaryFunction_dPsiMT (d_phi_t, d_phi_0, mu);

  // Iterate until max number of iterations, interval convergence or a value satisfies the sufficient decrease, Equation 1.1, and curvature condition, Equation 1.2 [More, Thuente 1994]
  auto t_linesearch_start = std::chrono::high_resolution_clock::now();
  while (!interval_converged && step_iterations < max_step_iterations && !(psi_t <= 0 /*Sufficient Decrease*/ && d_phi_t <= -nu * d_phi_0 /*Curvature Condition*/))
  {
    auto t_trial_start = std::chrono::high_resolution_clock::now();
    // Use auxiliary function if interval I is not closed
    if (open_interval)
    {
      a_t = trialValueSelectionMT (a_l, f_l, g_l,
                                   a_u, f_u, g_u,
                                   a_t, psi_t, d_psi_t);
    }
    else
    {
      a_t = trialValueSelectionMT (a_l, f_l, g_l,
                                   a_u, f_u, g_u,
                                   a_t, phi_t, d_phi_t);
    }
    auto t_trial_end = std::chrono::high_resolution_clock::now();
    g_step_trial_time += std::chrono::duration<double, std::milli>(t_trial_end - t_trial_start).count();

    a_t = std::min (a_t, step_max);
    a_t = std::max (a_t, step_min);

    x_t = x + step_dir * a_t;

    auto t_matrix_build_start = std::chrono::high_resolution_clock::now();
    final_transformation_ = (Eigen::Translation<float, 3> (static_cast<float> (x_t (0)), static_cast<float> (x_t (1)), static_cast<float> (x_t (2))) *
                             Eigen::AngleAxis<float> (static_cast<float> (x_t (3)), Eigen::Vector3f::UnitX ()) *
                             Eigen::AngleAxis<float> (static_cast<float> (x_t (4)), Eigen::Vector3f::UnitY ()) *
                             Eigen::AngleAxis<float> (static_cast<float> (x_t (5)), Eigen::Vector3f::UnitZ ())).matrix ();
    auto t_matrix_build_end = std::chrono::high_resolution_clock::now();
    g_step_matrix_build_loop_time += std::chrono::duration<double, std::milli>(t_matrix_build_end - t_matrix_build_start).count();

    // New transformed point cloud
    // Done on final cloud to prevent wasted computation
    auto t_point_transform_start = std::chrono::high_resolution_clock::now();
    transformPointCloud (*input_, trans_cloud, final_transformation_);
    auto t_point_transform_end = std::chrono::high_resolution_clock::now();
    g_step_point_transform_loop_time += std::chrono::duration<double, std::milli>(t_point_transform_end - t_point_transform_start).count();

    // Updates score, gradient. Values stored to prevent wasted computation.
    // Compute Hessian here to avoid re-computing neighbors later if step is accepted
    auto t_deriv_start = std::chrono::high_resolution_clock::now();
    score = computeDerivatives (score_gradient, hessian, trans_cloud, x_t, true);
    auto t_deriv_end = std::chrono::high_resolution_clock::now();
    g_step_derivatives_time += std::chrono::duration<double, std::milli>(t_deriv_end - t_deriv_start).count();

    // Calculate phi(alpha_t+)
    phi_t = -score;
    // Calculate phi'(alpha_t+)
    d_phi_t = -(score_gradient.dot (step_dir));

    // Calculate psi(alpha_t+)
    psi_t = auxiliaryFunction_PsiMT (a_t, phi_t, phi_0, d_phi_0, mu);
    // Calculate psi'(alpha_t+)
    d_psi_t = auxiliaryFunction_dPsiMT (d_phi_t, d_phi_0, mu);

    // Check if I is now a closed interval
    if (open_interval && (psi_t <= 0 && d_psi_t >= 0))
    {
      open_interval = false;

      // Converts f_l and g_l from psi to phi
      f_l = f_l + phi_0 - mu * d_phi_0 * a_l;
      g_l = g_l + mu * d_phi_0;

      // Converts f_u and g_u from psi to phi
      f_u = f_u + phi_0 - mu * d_phi_0 * a_u;
      g_u = g_u + mu * d_phi_0;
    }

    auto t_interval_start = std::chrono::high_resolution_clock::now();
    if (open_interval)
    {
      // Update interval end points using Updating Algorithm [More, Thuente 1994]
      interval_converged = updateIntervalMT (a_l, f_l, g_l,
                                             a_u, f_u, g_u,
                                             a_t, psi_t, d_psi_t);
    }
    else
    {
      // Update interval end points using Modified Updating Algorithm [More, Thuente 1994]
      interval_converged = updateIntervalMT (a_l, f_l, g_l,
                                             a_u, f_u, g_u,
                                             a_t, phi_t, d_phi_t);
    }
    auto t_interval_end = std::chrono::high_resolution_clock::now();
    g_step_interval_time += std::chrono::duration<double, std::milli>(t_interval_end - t_interval_start).count();

    step_iterations++;
  }
  auto t_linesearch_end = std::chrono::high_resolution_clock::now();
  g_step_linesearch_time = std::chrono::duration<double, std::milli>(t_linesearch_end - t_linesearch_start).count();
  g_step_iterations = step_iterations;

  // Hessian is now computed inside the loop (computeDerivatives with true), so no need to recompute it here.
  // This saves ~15-20ms of neighbor search and allocation overhead.

  auto t_step_end = std::chrono::high_resolution_clock::now();
  g_step_total_time = std::chrono::duration<double, std::milli>(t_step_end - t_step_start).count();

  return (a_t);
}


template<typename PointSource, typename PointTarget>
double pclomp::NormalDistributionsTransform<PointSource, PointTarget>::calculateScore(const PointCloudSource & trans_cloud) const
{
	double score = 0;

	for (std::size_t idx = 0; idx < trans_cloud.points.size(); idx++)
	{
		PointSource x_trans_pt = trans_cloud.points[idx];

		// Find neighbors (Radius search has been experimentally faster than direct neighbor checking.
		std::vector<TargetGridLeafConstPtr> neighborhood;
		std::vector<float> distances;
		// switch (search_method) {
		// case KDTREE:
		// 	target_cells_.radiusSearch(x_trans_pt, resolution_, neighborhood, distances);
		// 	break;
		// case DIRECT26:
		// 	target_cells_.getNeighborhoodAtPoint(x_trans_pt, neighborhood);
		// 	break;
		// default:
		// case DIRECT7:
		// 	target_cells_.getNeighborhoodAtPoint7(x_trans_pt, neighborhood);
		// 	break;
		// case DIRECT1:
		// 	target_cells_.getNeighborhoodAtPoint1(x_trans_pt, neighborhood);
		// 	break;
		// }
               
    target_cells_.getNeighborhoodAtPoint7(x_trans_pt, neighborhood);
		for (typename std::vector<TargetGridLeafConstPtr>::iterator neighborhood_it = neighborhood.begin(); neighborhood_it != neighborhood.end(); neighborhood_it++)
		{
			TargetGridLeafConstPtr cell = *neighborhood_it;

			Eigen::Vector3d x_trans = Eigen::Vector3d(x_trans_pt.x, x_trans_pt.y, x_trans_pt.z);

			// Denorm point, x_k' in Equations 6.12 and 6.13 [Magnusson 2009]
			x_trans -= cell->getMean();
			// Uses precomputed covariance for speed.
			Eigen::Matrix3d c_inv = cell->getInverseCov();

			// e^(-d_2/2 * (x_k - mu_k)^T Sigma_k^-1 (x_k - mu_k)) Equation 6.9 [Magnusson 2009]
			double e_x_cov_x = exp(-gauss_d2_ * x_trans.dot(c_inv * x_trans) / 2);
			// Calculate probability of transformed points existence, Equation 6.9 [Magnusson 2009]
			double score_inc = -gauss_d1_ * e_x_cov_x - gauss_d3_;

			score += score_inc / neighborhood.size();
		}
	}
	return (score) / static_cast<double> (trans_cloud.size());
}

#endif // PCL_REGISTRATION_NDT_IMPL_H_
