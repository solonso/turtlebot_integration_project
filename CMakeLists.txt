cmake_minimum_required(VERSION 3.0.2)
project(integration_project)

find_package(catkin REQUIRED COMPONENTS
  nav_msgs
  rospy
  std_msgs
  sensor_msgs
  cv_bridge
  geometry_msgs  # for service messages
  message_generation  # for service messages
  roscpp
  pcl_ros
)

################## Service Generation #######################
 

catkin_python_setup()

 
###############################################################

generate_messages(
  DEPENDENCIES
  std_msgs
  geometry_msgs
)

catkin_package(
  CATKIN_DEPENDS rospy sensor_msgs std_msgs cv_bridge geometry_msgs message_runtime
)
 
include_directories(
# include
  ${catkin_INCLUDE_DIRS}
)

# Install Python scripts
catkin_install_python(PROGRAMS
  scripts/explore_tree_node.py
  sensors/pointcloud_node.py0
  DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION}
)

install(DIRECTORY
  launch
  DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION}
)

add_executable(new_cloud_filter_node utils/cloud_filter_node.cpp)
target_link_libraries(new_cloud_filter_node ${catkin_LIBRARIES})
