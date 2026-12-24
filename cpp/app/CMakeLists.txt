cmake_minimum_required(VERSION 3.16)
project(intan_sorter_gui CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_AUTOMOC ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

find_package(Qt6 REQUIRED COMPONENTS Widgets)
find_package(Threads REQUIRED)

set(CORE_DIR ${CMAKE_CURRENT_SOURCE_DIR}/..)

add_executable(intan_sorter_gui
  main.cpp
  mock_source.cpp
  state_store.cpp
  worker.cpp
  multi_channel_panel.cpp
  ${CORE_DIR}/src/detector.cpp
  ${CORE_DIR}/src/rolling_model.cpp
  ${CORE_DIR}/src/model_fit.cpp
  ${CORE_DIR}/src/online_sorter.cpp)

target_include_directories(intan_sorter_gui PRIVATE
  ${CORE_DIR}/include
  ${CORE_DIR}/third_party/eigen)

target_link_libraries(intan_sorter_gui PRIVATE Qt6::Widgets Threads::Threads)

# Windows 子系统：GUI 应用（不弹控制台）
if(WIN32)
  set_target_properties(intan_sorter_gui PROPERTIES WIN32_EXECUTABLE TRUE)
endif()
