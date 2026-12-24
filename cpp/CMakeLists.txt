cmake_minimum_required(VERSION 3.16)
project(intan_sorter_core CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

add_library(sorter_core STATIC src/detector.cpp)
target_include_directories(sorter_core PUBLIC include)

add_executable(parity_detect tests/parity_detect.cpp)
target_link_libraries(parity_detect PRIVATE sorter_core)

# 后续引入 Eigen（header-only）用于 PCA/GMM 线性代数：
# find_package(Eigen3 CONFIG) 或 FetchContent，target_link_libraries(sorter_core PUBLIC Eigen3::Eigen)
