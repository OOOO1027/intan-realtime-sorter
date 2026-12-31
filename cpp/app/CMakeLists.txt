cmake_minimum_required(VERSION 3.16)
project(intan_sorter_gui CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_AUTOMOC ON)
if(MSVC)
  add_compile_options(/utf-8)
endif()
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

find_package(Qt6 REQUIRED COMPONENTS Widgets)
find_package(Threads REQUIRED)

set(CORE_DIR ${CMAKE_CURRENT_SOURCE_DIR}/..)

add_executable(intan_sorter_gui
  main.cpp
  main_window.cpp
  mock_source.cpp
  rhx_client.cpp
  state_store.cpp
  worker.cpp
  multi_channel_panel.cpp
  single_channel_panel.cpp
  row_view_panel.cpp
  ${CORE_DIR}/src/detector.cpp
  ${CORE_DIR}/src/rolling_model.cpp
  ${CORE_DIR}/src/model_fit.cpp
  ${CORE_DIR}/src/online_sorter.cpp
  ${CORE_DIR}/src/spatial_sorter.cpp)

target_include_directories(intan_sorter_gui PRIVATE
  ${CORE_DIR}/include
  ${CORE_DIR}/third_party/eigen)

target_link_libraries(intan_sorter_gui PRIVATE Qt6::Widgets Threads::Threads ws2_32)

# RHX 客户端验证程序（连接真实 RHX）
add_executable(test_rhx
  test_rhx.cpp
  rhx_client.cpp
  ${CORE_DIR}/src/detector.cpp)
target_include_directories(test_rhx PRIVATE ${CORE_DIR}/include)
target_link_libraries(test_rhx PRIVATE Threads::Threads ws2_32)

# Windows 子系统：GUI 应用（不弹控制台）
if(WIN32)
  set_target_properties(intan_sorter_gui PROPERTIES WIN32_EXECUTABLE TRUE)
endif()
