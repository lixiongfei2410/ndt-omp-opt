#include <iostream>
#include <chrono>
#include <vector>
#include <iomanip>
#include <cmath>
#include <omp.h>

// 使用宏来切换：BENCHMARK_ALL 定义时测试所有方法，否则只测试 pclomp::NDT (DIRECT7)
// 编译时通过 -DBENCHMARK_ALL 来启用全量测试
#include <pcl/io/pcd_io.h>
#include <pcl/point_types.h>
#include <pcl/point_cloud.h>
#include <pcl/registration/ndt.h>
#include <pcl/registration/gicp.h>
#include <pcl/filters/voxel_grid.h>
#include <pcl/visualization/pcl_visualizer.h>

#include <pclomp/ndt_omp.h>
#include <pclomp/gicp_omp.h>

// align point clouds and measure processing time
struct AlignResult {
  double single_time;
  double total_time;
  double avg_time;
  double fitness;
};

AlignResult align(pcl::Registration<pcl::PointXYZ, pcl::PointXYZ>::Ptr registration, 
                  const pcl::PointCloud<pcl::PointXYZ>::Ptr& target_cloud, 
                  const pcl::PointCloud<pcl::PointXYZ>::Ptr& source_cloud,
                  const Eigen::Matrix4f& initial_guess = Eigen::Matrix4f::Identity()) {
  registration->setInputTarget(target_cloud);
  registration->setInputSource(source_cloud);
  pcl::PointCloud<pcl::PointXYZ>::Ptr aligned(new pcl::PointCloud<pcl::PointXYZ>());

  auto t1 = std::chrono::high_resolution_clock::now();
  registration->align(*aligned, initial_guess);
  auto t2 = std::chrono::high_resolution_clock::now();
  auto duration = std::chrono::duration_cast<std::chrono::microseconds>(t2 - t1);
  double single_time = duration.count() / 1000.0;

  std::vector<double> times;
  // for(int i=0; i<10; i++) {
  //   auto t_start = std::chrono::high_resolution_clock::now();
  //   registration->align(*aligned);
  //   auto t_end = std::chrono::high_resolution_clock::now();
  //   auto dur = std::chrono::duration_cast<std::chrono::microseconds>(t_end - t_start);
  //   times.push_back(dur.count() / 1000.0);
  // }
  auto t3 = std::chrono::high_resolution_clock::now();
  auto duration2 = std::chrono::duration_cast<std::chrono::microseconds>(t3 - t2);
  double total_time = duration2.count() / 1000.0;
  double avg_time = total_time / 10.0;
  
  // Time and call getFitnessScore
  auto t_fitness_start = std::chrono::high_resolution_clock::now();
  double fitness = registration->getFitnessScore();
  auto t_fitness_end = std::chrono::high_resolution_clock::now();
  double fitness_time = std::chrono::duration<double, std::milli>(t_fitness_end - t_fitness_start).count();
  
  // Try to call calculateScore for pclomp::NDT and time it
  double calculate_score = 0.0;
  double calculate_time = 0.0;
  auto ndt_omp = std::dynamic_pointer_cast<pclomp::NormalDistributionsTransform<pcl::PointXYZ, pcl::PointXYZ>>(registration);
  if (ndt_omp) {
    auto t_calculate_start = std::chrono::high_resolution_clock::now();
    calculate_score = ndt_omp->calculateScore(*aligned);
    auto t_calculate_end = std::chrono::high_resolution_clock::now();
    calculate_time = std::chrono::duration<double, std::milli>(t_calculate_end - t_calculate_start).count();
    std::cout << "Fitness Score (getFitnessScore): " << std::fixed << std::setprecision(6) << fitness << " (time: " << std::fixed << std::setprecision(3) << fitness_time << " ms)" << std::endl;
    std::cout << "Calculate Score (calculateScore): " << std::fixed << std::setprecision(6) << calculate_score << " (time: " << std::fixed << std::setprecision(3) << calculate_time << " ms)" << std::endl;
  } else {
    std::cout << "Fitness Score (getFitnessScore): " << std::fixed << std::setprecision(6) << fitness << " (time: " << std::fixed << std::setprecision(3) << fitness_time << " ms)" << std::endl;
  }

  return AlignResult{single_time, total_time, avg_time, fitness};
}


int main(int argc, char** argv) {
  if(argc != 3) {
    std::cout << "usage: align target.pcd source.pcd" << std::endl;
    return 0;
  }

  std::string target_pcd = argv[1];
  std::string source_pcd = argv[2];

  pcl::PointCloud<pcl::PointXYZ>::Ptr target_cloud(new pcl::PointCloud<pcl::PointXYZ>());
  pcl::PointCloud<pcl::PointXYZ>::Ptr source_cloud(new pcl::PointCloud<pcl::PointXYZ>());

  if(pcl::io::loadPCDFile(target_pcd, *target_cloud)) {
    std::cerr << "failed to load " << target_pcd << std::endl;
    return 0;
  }
  if(pcl::io::loadPCDFile(source_pcd, *source_cloud)) {
    std::cerr << "failed to load " << source_pcd << std::endl;
    return 0;
  }

  std::cout << "Target cloud size: " << target_cloud->size() << " points" << std::endl;
  std::cout << "Source cloud size: " << source_cloud->size() << " points" << std::endl;

  // downsampling
  // pcl::PointCloud<pcl::PointXYZ>::Ptr downsampled(new pcl::PointCloud<pcl::PointXYZ>());

  // pcl::VoxelGrid<pcl::PointXYZ> voxelgrid;
  // voxelgrid.setLeafSize(0.1f, 0.1f, 0.1f);

  // voxelgrid.setInputCloud(target_cloud);
  // voxelgrid.filter(*downsampled);
  // *target_cloud = *downsampled;

  // voxelgrid.setInputCloud(source_cloud);
  // voxelgrid.filter(*downsampled);
  // source_cloud = downsampled;

  std::cout << " Target: " << target_cloud->size() << ", Source: " << source_cloud->size() << std::endl;

  // ROS2 does not need Time::init()

  // benchmark
  std::cout << std::endl;
  std::cout << "====================================================================================================================" << std::endl;
  std::cout << "| Method                    | Threads | Single [msec] | Total 10x [msec] | Avg 10x [msec] | Fitness  |" << std::endl;
  std::cout << "====================================================================================================================" << std::endl;

#ifdef BENCHMARK_ALL
  // pcl::GICP
  {
    pcl::GeneralizedIterativeClosestPoint<pcl::PointXYZ, pcl::PointXYZ>::Ptr gicp(new pcl::GeneralizedIterativeClosestPoint<pcl::PointXYZ, pcl::PointXYZ>());
    AlignResult result = align(gicp, target_cloud, source_cloud);
    std::cout << "| " << std::left << std::setw(23) << "pcl::GICP" << " | " 
              << std::right << std::setw(7) << 1 << " | "
              << std::fixed << std::setw(13) << result.single_time << " | "
              << std::fixed << std::setw(16) << result.total_time << " | "
              << std::fixed << std::setw(14) << result.avg_time << " | "
              << std::fixed << std::setw(8) << result.fitness << "  |" << std::endl;
  }

  // pclomp::GICP
  {
    pclomp::GeneralizedIterativeClosestPoint<pcl::PointXYZ, pcl::PointXYZ>::Ptr gicp_omp(new pclomp::GeneralizedIterativeClosestPoint<pcl::PointXYZ, pcl::PointXYZ>());
    AlignResult result = align(gicp_omp, target_cloud, source_cloud);
    std::cout << "| " << std::left << std::setw(23) << "pclomp::GICP" << " | " 
              << std::right << std::setw(7) << 1 << " | "
              << std::fixed << std::setw(13) << result.single_time << " | "
              << std::fixed << std::setw(16) << result.total_time << " | "
              << std::fixed << std::setw(14) << result.avg_time << " | "
              << std::fixed << std::setw(8) << result.fitness << "  |" << std::endl;
  }

  // pcl::NDT
  {
    pcl::NormalDistributionsTransform<pcl::PointXYZ, pcl::PointXYZ>::Ptr ndt(new pcl::NormalDistributionsTransform<pcl::PointXYZ, pcl::PointXYZ>());
    ndt->setResolution(1.0);
    AlignResult result = align(ndt, target_cloud, source_cloud);
    std::cout << "| " << std::left << std::setw(23) << "pcl::NDT" << " | " 
              << std::right << std::setw(7) << 1 << " | "
              << std::fixed << std::setw(13) << result.single_time << " | "
              << std::fixed << std::setw(16) << result.total_time << " | "
              << std::fixed << std::setw(14) << result.avg_time << " | "
              << std::fixed << std::setw(8) << result.fitness << "  |" << std::endl;
  }

  // pclomp::NDT (KDTREE)
  {
    std::vector<int> num_threads = {1, 8};
    pclomp::NormalDistributionsTransform<pcl::PointXYZ, pcl::PointXYZ>::Ptr ndt_omp(new pclomp::NormalDistributionsTransform<pcl::PointXYZ, pcl::PointXYZ>());
    ndt_omp->setResolution(1.0);
    ndt_omp->setNeighborhoodSearchMethod(pclomp::KDTREE);
    for(int n : num_threads) {
      ndt_omp->setNumThreads(n);
      AlignResult result = align(ndt_omp, target_cloud, source_cloud);
      std::cout << "| " << std::left << std::setw(23) << "pclomp::NDT (KDTREE)" << " | " 
                << std::right << std::setw(7) << n << " | "
                << std::fixed << std::setw(13) << result.single_time << " | "
                << std::fixed << std::setw(16) << result.total_time << " | "
                << std::fixed << std::setw(14) << result.avg_time << " | "
                << std::fixed << std::setw(8) << result.fitness << "  |" << std::endl;
    }
  }

  // pclomp::NDT (DIRECT7)
  {
    std::vector<int> num_threads = {1, 8};
    pclomp::NormalDistributionsTransform<pcl::PointXYZ, pcl::PointXYZ>::Ptr ndt_omp(new pclomp::NormalDistributionsTransform<pcl::PointXYZ, pcl::PointXYZ>());
    ndt_omp->setResolution(1.0);
    ndt_omp->setNeighborhoodSearchMethod(pclomp::DIRECT7);
    for(int n : num_threads) {
      ndt_omp->setNumThreads(n);
      AlignResult result = align(ndt_omp, target_cloud, source_cloud);
      std::cout << "| " << std::left << std::setw(23) << "pclomp::NDT (DIRECT7)" << " | " 
                << std::right << std::setw(7) << n << " | "
                << std::fixed << std::setw(13) << result.single_time << " | "
                << std::fixed << std::setw(16) << result.total_time << " | "
                << std::fixed << std::setw(14) << result.avg_time << " | "
                << std::fixed << std::setw(8) << result.fitness << "  |" << std::endl;
    }
  }

  // pclomp::NDT (DIRECT1)
  {
    std::vector<int> num_threads = {1, 8};
    pclomp::NormalDistributionsTransform<pcl::PointXYZ, pcl::PointXYZ>::Ptr ndt_omp(new pclomp::NormalDistributionsTransform<pcl::PointXYZ, pcl::PointXYZ>());
    ndt_omp->setResolution(1.0);
    ndt_omp->setNeighborhoodSearchMethod(pclomp::DIRECT1);
    for(int n : num_threads) {
      ndt_omp->setNumThreads(n);
      AlignResult result = align(ndt_omp, target_cloud, source_cloud);
      std::cout << "| " << std::left << std::setw(23) << "pclomp::NDT (DIRECT1)" << " | " 
                << std::right << std::setw(7) << n << " | "
                << std::fixed << std::setw(13) << result.single_time << " | "
                << std::fixed << std::setw(16) << result.total_time << " | "
                << std::fixed << std::setw(14) << result.avg_time << " | "
                << std::fixed << std::setw(8) << result.fitness << "  |" << std::endl;
    }
  }
#else
  // pclomp::NDT (DIRECT7) - default with initial guess (Z-axis rotation by 5 deg CCW)
  {
    // Create initial guess: Z-axis rotation by 5 degrees counter-clockwise
    Eigen::Matrix4f initial_guess = Eigen::Matrix4f::Identity();
    double angle = 0.0 * M_PI / 180.0;  // 5 degrees to radians
    initial_guess(0, 0) = cos(angle);
    initial_guess(0, 1) = -sin(angle);
    initial_guess(1, 0) = sin(angle);
    initial_guess(1, 1) = cos(angle);
    
    std::cout << "Initial guess (Z-axis rotation by 5 deg CCW):" << std::endl;
    std::cout << initial_guess << std::endl;
    
    std::vector<int> num_threads = {8};
    pclomp::NormalDistributionsTransform<pcl::PointXYZ, pcl::PointXYZ>::Ptr ndt_omp(new pclomp::NormalDistributionsTransform<pcl::PointXYZ, pcl::PointXYZ>());
    ndt_omp->setResolution(1.0);
    ndt_omp->setNeighborhoodSearchMethod(pclomp::DIRECT7);
    for(int n : num_threads) {
      ndt_omp->setNumThreads(n);
      AlignResult result = align(ndt_omp, target_cloud, source_cloud, initial_guess);
      std::cout << "| " << std::left << std::setw(23) << "pclomp::NDT (DIRECT7)" << " | " 
                << std::right << std::setw(7) << n << " | "
                << std::fixed << std::setw(13) << result.single_time << " | "
                << std::fixed << std::setw(16) << result.total_time << " | "
                << std::fixed << std::setw(14) << result.avg_time << " | "
                << std::fixed << std::setw(8) << result.fitness << "  |" << std::endl;
    }
  }
#endif

  std::cout << "====================================================================================================================" << std::endl;

  // visualization
  // pcl::visualization::PCLVisualizer vis("vis");
  // pcl::visualization::PointCloudColorHandlerCustom<pcl::PointXYZ> target_handler(target_cloud, 255.0, 0.0, 0.0);
  // pcl::visualization::PointCloudColorHandlerCustom<pcl::PointXYZ> source_handler(source_cloud, 0.0, 255.0, 0.0);
  // pcl::visualization::PointCloudColorHandlerCustom<pcl::PointXYZ> aligned_handler(aligned, 0.0, 0.0, 255.0);
  // vis.addPointCloud(target_cloud, target_handler, "target");
  // vis.addPointCloud(source_cloud, source_handler, "source");
  // vis.addPointCloud(aligned, aligned_handler, "aligned");
  // vis.spin();

  return 0;
}
