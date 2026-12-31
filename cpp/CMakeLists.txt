cmake_minimum_required(VERSION 3.16)
project(intan_sorter_core CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

add_library(sorter_core STATIC
  src/detector.cpp
  src/rolling_model.cpp
  src/model_fit.cpp
  src/online_sorter.cpp
  src/spatial_sorter.cpp)
target_include_directories(sorter_core PUBLIC include third_party/eigen)
find_package(Threads REQUIRED)
target_link_libraries(sorter_core PUBLIC Threads::Threads)

add_executable(parity_detect tests/parity_detect.cpp)
target_link_libraries(parity_detect PRIVATE sorter_core)

add_executable(parity_predict tests/parity_predict.cpp)
target_link_libraries(parity_predict PRIVATE sorter_core)

add_executable(parity_fit tests/parity_fit.cpp)
target_link_libraries(parity_fit PRIVATE sorter_core)

add_executable(parity_sorter tests/parity_sorter.cpp)
target_link_libraries(parity_sorter PRIVATE sorter_core)
