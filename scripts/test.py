# #!/usr/bin/env python3
# import numpy as np
# import matplotlib.pyplot as plt

# # Bresenham's line algorithm
# def bresenham(x0, y0, x1, y1):
#     """Generate points on a line from (x0, y0) to (x1, y1) using Bresenham's algorithm."""
#     points = []
#     dx = abs(x1 - x0)
#     dy = abs(y1 - y0)

#     x, y = x0, y0
#     sx = 1 if x0 < x1 else -1
#     sy = 1 if y0 < y1 else -1

#     if dx > dy:
#         err = dx / 2.0
#         while x != x1:
#             points.append((x, y))
#             err -= dy
#             if err < 0:
#                 y += sy
#                 err += dx
#             x += sx
#     else:
#         err = dy / 2.0
#         while y != y1:
#             points.append((x, y))
#             err -= dx
#             if err < 0:
#                 x += sx
#                 err += dy
#             y += sy

#     points.append((x, y))
#     return points

# # Create a test map
# map_size = (50, 50)
# test_map = np.zeros(map_size, dtype=int)

# # Add some walls (value 100)
# test_map[20:30, 25] = 100
# test_map[35, 15:35] = 100

# # Origin of the viewpoint
# origin = (27, 20)
# radius = 15

# # Generate visible cells using raytracing
# visible_cells = set()
# for angle in np.linspace(0, 2 * np.pi, 360):
#     x_end = int(origin[0] + radius * np.cos(angle))
#     y_end = int(origin[1] + radius * np.sin(angle))
#     for x, y in bresenham(origin[0], origin[1], x_end, y_end):
#         if 0 <= x < map_size[0] and 0 <= y < map_size[1]:
#             visible_cells.add((x, y))
#             if test_map[x, y] == 100:
#                 break
#         else:
#             break

# # Visualize the result
# visible_map = np.zeros_like(test_map, dtype=int)
# for x, y in visible_cells:
#     visible_map[x, y] = 50  # mark visible area

# # Overlay walls
# visible_map[test_map == 100] = 100

# plt.figure(figsize=(8, 8))
# plt.imshow(visible_map.T, origin='lower', cmap='hot', interpolation='none')
# plt.plot(origin[0], origin[1], 'bo')  # plot viewpoint
# plt.title("Raytraced Visible Area (with Bresenham)")
# plt.colorbar(label='Cell Value')
# plt.grid(True)
# plt.show()


# from hands_on_planning_project.planners.online_planning_conti import OnlinePlanning

# from planners.online_planning_conti import Conti_Planner
# planner = Conti_Planner

#!/usr/bin/env python
import rospy
from nav_msgs.msg import Path
from geometry_msgs.msg import PoseStamped
from math import sin

def publish_test_path():
    rospy.init_node("test_path_publisher")
    path_pub = rospy.Publisher("/planned_path", Path, queue_size=1)

    rate = rospy.Rate(1)  # 1 Hz
    frame_id = "world_ned"  # Assicurati che corrisponda a tf frame usato in RViz

    while not rospy.is_shutdown():
        path = Path()
        path.header.stamp = rospy.Time.now()
        path.header.frame_id = frame_id

        # Esempio: una curva a S
        for i in range(50):
            pose = PoseStamped()
            pose.header.stamp = rospy.Time.now()
            pose.header.frame_id = frame_id
            pose.pose.position.x = i * 0.1
            pose.pose.position.y = 0.5 * sin(i * 0.1)
            pose.pose.position.z = 0.0
            pose.pose.orientation.w = 1.0  # no rotation
            path.poses.append(pose)

        path_pub.publish(path)
        rate.sleep()

if __name__ == "__main__":
    try:
        publish_test_path()
    except rospy.ROSInterruptException:
        pass

