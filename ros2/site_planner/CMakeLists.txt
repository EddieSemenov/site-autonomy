cmake_minimum_required(VERSION 3.16)
project(site_planner LANGUAGES CXX)

if(NOT CMAKE_CXX_STANDARD)
  set(CMAKE_CXX_STANDARD 17)
endif()
if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(visualization_msgs REQUIRED)

# ROS-free planning core
add_library(grid_planner src/grid_planner.cpp)
target_include_directories(grid_planner PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>)

add_executable(site_planner_node src/site_planner_node.cpp)
target_link_libraries(site_planner_node grid_planner)
ament_target_dependencies(site_planner_node rclcpp nav_msgs geometry_msgs visualization_msgs)

install(TARGETS grid_planner site_planner_node
  ARCHIVE DESTINATION lib
  LIBRARY DESTINATION lib
  RUNTIME DESTINATION lib/${PROJECT_NAME})
install(DIRECTORY include/ DESTINATION include)
install(DIRECTORY launch rviz maps DESTINATION share/${PROJECT_NAME})

if(BUILD_TESTING)
  add_executable(test_grid_planner test/test_grid_planner.cpp)
  target_link_libraries(test_grid_planner grid_planner)
  add_test(NAME test_grid_planner
    COMMAND test_grid_planner ${CMAKE_CURRENT_SOURCE_DIR}/maps/site_map.yaml ${CMAKE_CURRENT_SOURCE_DIR}/maps/mission.csv)
endif()

ament_package()
