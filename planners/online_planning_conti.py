import numpy as np
import copy
import rospy
import tf
from tqdm import tqdm
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Path 
from planners.dubins import Dubins
from visualization_msgs.msg import Marker,MarkerArray
from geometry_msgs.msg import Point 

def wrap_angle(angle):
    return (angle + (2.0 * np.pi * np.floor((np.pi - angle) / (2.0 * np.pi))))

class StateValidityChecker:
    def __init__(self, distance=0.2, is_unknown_valid=True):
        self.map = None
        self.resolution = None
        self.origin = None
        self.there_is_map = False
        self.distance = distance
        self.is_unknown_valid = is_unknown_valid

    def set(self, data, resolution, origin):
        self.map = data
        self.resolution = resolution
        self.origin = np.array(origin)
        self.there_is_map = True

    def is_valid(self, pose):
        coord_robo_pos = self.__position_to_map__(pose)
        max_x, max_y = self.map.shape
        radius_cells = max(1, int(self.distance / self.resolution))

        for i in range(-radius_cells, radius_cells + 1):
            for j in range(-radius_cells, radius_cells + 1):
                if i**2 + j**2 > radius_cells**2:
                    continue
                x = coord_robo_pos[0] + i
                y = coord_robo_pos[1] + j

                if x < 0 or x >= max_x or y < 0 or y >= max_y:
                    if not self.is_unknown_valid:
                        return False
                    continue

                cell_value = self.map[x, y]
                if cell_value == 100 or (cell_value == -1 and not self.is_unknown_valid):
                    return False

        return True

    def check_path(self, path, step_size=0.05):
        if len(path) < 2:
            return True

        path = np.array(path)
        for i in range(len(path) - 1):
            start = path[i]
            end = path[i + 1]
            vec = end - start
            dist = np.linalg.norm(vec)

            if dist == 0:
                if not self.is_valid(start.tolist()):
                    return False
                continue

            num_steps = max(1, int(dist / step_size))

            for j in range(num_steps + 1):
                interpolation = j / num_steps
                point = (1 - interpolation) * start + interpolation * end
                if not self.is_valid(point.tolist()):
                    return False

        return True

    def __position_to_map__(self, pose):
        x = int(round((pose[0] - self.origin[0]) / self.resolution))
        y = int(round((pose[1] - self.origin[1]) / self.resolution))
        return (x, y)

class Conti_Planner:
    def __init__(self, start, goal,goal_proximity, state_validity_checker, max_iterations=10000, dominion=[-10, 10, -10, 10], dq=1.5, p=0.4):
        self.svc = state_validity_checker
        self.max_iter = max_iterations
        self.dominion = dominion
        self.dq = dq
        self.p = p

        self.pathPub = rospy.Publisher("/turtlebot/planning_path", Path, queue_size=1, latch=True)
        self.treePub = rospy.Publisher("/turtlebot/rrt_tree", MarkerArray, queue_size=1, latch=True)
        self.tree_markers = MarkerArray()
        self.dubins = Dubins(radius=0.2, point_separation=0.05)

        if len(start) == 2:
            start = list(start) + [0.0]
        else:
            start = list(start)

        self.goal = goal
        self.goal_proximity= goal_proximity
        self.start = start
        self.nodes = [{
            'point': np.array(self.start),
            'parent': None,
            'cost': 0,
            'segment': [np.array(self.start)]
        }]

   
    def list_to_path(self, points_list):
        path = Path()
        path.header.frame_id = "map"
        path.header.stamp = rospy.Time.now()

        for point in points_list:
            pose = PoseStamped()
            pose.header.frame_id = "map"
            pose.header.stamp = rospy.Time.now()
            pose.pose.position.x = point[0]
            pose.pose.position.y = point[1]
            pose.pose.position.z = 0.0
            quat = tf.transformations.quaternion_from_euler(0, 0, point[2])
            pose.pose.orientation.x = quat[0]
            pose.pose.orientation.y = quat[1]
            pose.pose.orientation.z = quat[2]
            pose.pose.orientation.w = quat[3]
            path.poses.append(pose)

        return path

    def compute_path(self, q_goal):
        # Ensure the goal is a 3D point (x, y, yaw)
        q_goal = np.array([q_goal[0], q_goal[1], 0.0]) if len(q_goal) == 2 else np.array(q_goal)

        for _ in tqdm(range(self.max_iter)):
            q_rand = self.find_valid_random_point()
            if q_rand is None:
                continue

            q_near = self.nearest_vertex(q_rand)
            if q_near is None:
                continue

            q_new, segment = self.steer(q_near['point'], q_rand)
            if q_new is None or segment is None:
                continue

            # Important: check the segment AFTER discretizing finely enough!
            if not self.check_segment(segment):
                continue

            cost = q_near['cost'] + np.sum(np.linalg.norm(np.diff(segment, axis=0), axis=1))
            new_node = self.add_new_node(q_new, q_near, cost, segment=segment)
            if new_node is None:
                continue

            # Check if goal is reached (within a threshold)
            if np.linalg.norm(new_node['point'][:2] - q_goal[:2]) <= self.goal_proximity:
                goal_q, goal_segment = self.steer(new_node['point'], q_goal)
                if goal_q is None or goal_segment is None:
                    continue

                if not self.check_segment(goal_segment):
                    continue

                goal_cost = new_node['cost'] + np.sum(np.linalg.norm(np.diff(goal_segment, axis=0), axis=1))
                goal_node = self.add_new_node(q_goal, new_node, goal_cost, segment=goal_segment)
                if goal_node is None:
                    continue

                # Reconstruct the full path to goal
                total_path = self.reconstruct_path(goal_node)

                # Publish the path to RViz
                path_msg = self.list_to_path(total_path)
                self.pathPub.publish(path_msg)

                # Double-check path validity (optional but safe)
                if self.svc.check_path([p[:2] for p in total_path]):
                    return total_path

        return []

        # Note: 
        # If the visualized path crosses obstacles, it could be because:
        # 1. `steer()` generates segments without enough intermediate points, so obstacle collisions between start and end aren't caught.
        # 2. `check_segment()` might only check sparse points, missing collisions in between.
        # 3. Resolution of collision checking might be too low. You may need to interpolate more points between nodes for finer collision detection.
        # 4. Map or occupancy grid used in `svc.check_path()` might not perfectly match the RViz visualization.

        # Solution hints:
        # - Discretize segments finely during `steer`.
        # - Improve `check_segment` to check intermediate points properly.
        # - Visualize segments with higher density if possible.

    # def add_new_node(self, new_point, parent_node, new_node_cost, segment=None):
    #     # if segment is not None:
    #     #     if not self.check_segment(segment):
    #     #         return None

    #     parent_point = parent_node['point'] if parent_node else None
    #     new_node = {
    #         'point': new_point,
    #         'parent': parent_point,
    #         'cost': new_node_cost,
    #         'segment': segment
    #     }
    #     self.nodes.append(new_node)

    #     self.tree_path = Path()
    #     self.tree_path.header.frame_id = "world_ned"
    #     self.tree_path.header.stamp = rospy.Time.now()

    #     for node in self.nodes:
    #         if node['parent'] is None:
    #             continue
    #         parent_node = next((n for n in self.nodes if np.array_equal(n['point'], node['parent'])), None)
    #         if parent_node is None:
    #             continue
    #         if 'segment' not in node or node['segment'] is None:
    #             continue
    #         for pt in node['segment']:
    #             pose = PoseStamped()
    #             pose.header.frame_id = "map"
    #             pose.header.stamp = rospy.Time.now()
    #             pose.pose.position.x = pt[0]
    #             pose.pose.position.y = pt[1]
    #             pose.pose.position.z = 0.0
    #             quat = tf.transformations.quaternion_from_euler(0, 0, pt[2])
    #             pose.pose.orientation.x = quat[0]
    #             pose.pose.orientation.y = quat[1]
    #             pose.pose.orientation.z = quat[2]
    #             pose.pose.orientation.w = quat[3]
    #             self.tree_path.poses.append(pose)

    #     self.treePub.publish(self.tree_path)
    #     return new_node
    def add_new_node(self, new_point, parent_node, new_node_cost, segment=None):
        parent_point = parent_node['point'] if parent_node else None
        new_node = {
            'point': new_point,
            'parent': parent_point,
            'cost': new_node_cost,
            'segment': segment
        }
        self.nodes.append(new_node)

        if segment is not None and parent_point is not None:
            start_pt = segment[0]
            end_pt = segment[-1]

            marker = Marker()
            marker.header.frame_id = "odom"
            marker.header.stamp = rospy.Time.now()
            marker.ns = "rrt_tree"
            marker.id = len(self.tree_markers.markers)
            marker.type = Marker.LINE_LIST
            marker.action = Marker.ADD
            marker.pose.orientation.w = 1.0
            marker.scale.x = 0.02

            marker.color.r = 0.1
            marker.color.g = 0.6
            marker.color.b = 1.0
            marker.color.a = 1.0

            p_start = Point(x=start_pt[0], y=start_pt[1], z=0.0)
            p_end = Point(x=end_pt[0], y=end_pt[1], z=0.0)
            marker.points.append(p_start)
            marker.points.append(p_end)

            self.tree_markers.markers.append(marker)
            self.treePub.publish(self.tree_markers)

        return new_node



    def reconstruct_path(self, goal_node):
        full_path = []
        current = goal_node
        while current['parent'] is not None:
            full_path = current['segment'] + full_path
            current = next(node for node in self.nodes if np.array_equal(node['point'], current['parent']))
        full_path = [current['point']] + full_path
        return full_path

    def find_valid_random_point(self):
        qrand = self.sample_random_point()
        return qrand if self.svc.is_valid(qrand) else self.find_valid_random_point()

    # def nearest_vertex(self, q_rand):
    #     best = None
    #     best_cost = float('inf')
    #     if not self.nodes:
    #         rospy.logwarn("No nodes available to find nearest vertex.")
    #         return None
    #     if np.shape(np.array(q_rand))[-1] == 2:
    #         q_rand = np.append(q_rand, 0.0)

    #     for node in self.nodes:
    #         try:
    #             dub_opts = self.dubins.all_options(node['point'], np.array(q_rand))
    #             finite_opts = [opt for opt in dub_opts if opt[0] != float('inf')]
    #             for cost, mode, params in finite_opts:
    #                 path_pts = self.dubins.generate_points(node['point'], q_rand, mode, params)
    #                 if any(not self.svc.is_valid(p[:2]) for p in path_pts):
    #                     continue
    #                 if cost < best_cost:
    #                     best = node
    #                     best_cost = cost
    #                 break
    #         except Exception:
    #             rospy.logwarn(f"Error in nearest_vertex for node {node}")
    #             continue

    #     if best is None:
    #         rospy.logwarn("No valid nearest vertex found.")
    #     return best
    def nearest_vertex(self, q_rand):
        best = None
        best_cost = float('inf')
        if not self.nodes:
            rospy.logwarn("No nodes available to find nearest vertex.")
            return None

        if np.shape(np.array(q_rand))[-1] == 2:
            q_rand = np.append(q_rand, 0.0)

        for node in self.nodes:
            try:
                dub_opts = self.dubins.all_options(node['point'], q_rand)
                finite_opts = [opt for opt in dub_opts if opt[0] != float('inf')]
                finite_opts.sort(key=lambda x: x[0])  # Sort by cost ascending
                for cost, mode, params in finite_opts:
                    path_pts = self.dubins.generate_points(node['point'], q_rand, mode, params)
                    if all(self.svc.is_valid(p[:2]) for p in path_pts):
                        if cost < best_cost:
                            best = node
                            best_cost = cost
                        break  # Only need the first valid option
            except Exception as e:
                rospy.logwarn(f"Error in nearest_vertex for node {node}: {e}")
                continue

        if best is None:
            rospy.logwarn("No valid nearest vertex found.")
        return best
    
    def steer(self, q_near, q_rand):
        if np.shape(np.array(q_rand))[-1] == 2:
            q_rand = np.append(q_rand, 0.0)
        dub_opts = self.dubins.all_options(q_near, q_rand)
        finite_opts = [opt for opt in dub_opts if opt[0] != float('inf')]
        if not finite_opts:
            return None, None
        best_opt = min(finite_opts, key=lambda x: x[0])
        path_pts = self.dubins.generate_points(q_near, q_rand, best_opt[1], best_opt[2])
        if len(path_pts) < 2:
            return None, None

        dists = np.linalg.norm(np.diff(path_pts, axis=0), axis=1)
        cum_dists = np.hstack(([0], np.cumsum(dists)))
        idx = np.searchsorted(cum_dists, self.dq)
        if idx >= len(path_pts):
            idx = len(path_pts) - 1

        if not self.svc.check_path([p[:2] for p in path_pts[:idx + 1]], step_size=0.05):
            return None, None

        segment = []
        for pt in path_pts[:idx + 1]:
            if len(pt) == 3:
                segment.append(pt)
            else:
                segment.append([pt[0], pt[1], 0.0])


        q_new_xy = segment[-1][:2]
        delta = np.array(segment[-1][:2]) - np.array(segment[-2][:2])
        psi = np.arctan2(delta[1], delta[0])

        for i in range(len(segment)):
            segment[i][2] = psi

        q_new = np.array([q_new_xy[0], q_new_xy[1], psi])
        return q_new, segment

    def check_segment(self, segment):
        if hasattr(segment, "tolist"):
            return self.svc.check_path(segment.tolist(), step_size=0.05)
        return self.svc.check_path(segment, step_size=0.05)

    def find_near_nodes(self, new_point, max_dist):
        near = []
        new_point_arr = np.array(new_point[:2])
        for node in self.nodes:
            node_point_arr = np.array(node['point'][:2])
            if np.linalg.norm(new_point_arr - node_point_arr) <= max_dist:
                near.append(node)
        return near

    def sample_random_point(self):
        if np.random.random() < self.p:
            return (self.goal[0], self.goal[1], np.random.uniform(-np.pi, np.pi)) #works better need to find why
            # return (self.goal[0], self.goal[1],self.goal[2]) # not working well for particular yaw
        else:
            while True:
                x = np.random.uniform(self.dominion[0], self.dominion[1])
                y = np.random.uniform(self.dominion[2], self.dominion[3])
                map_idx = self.svc.__position_to_map__([x, y])
                if (0 <= map_idx[0] < self.svc.map.shape[0]) and (0 <= map_idx[1] < self.svc.map.shape[1]):
                    if self.svc.map[map_idx] == 0:
                        return (x, y, np.random.uniform(-np.pi, np.pi))

    def is_close(self, a, b, tol=0.01):
        if a is None or b is None:
            return False
        return np.linalg.norm(np.array(a[:2]) - np.array(b[:2])) <= tol
 

def compute_path(start_p, goal_p, state_validity_checker, dominion, max_iterations=1000):
    if not state_validity_checker.is_valid(start_p):
        return []

    planner = Conti_Planner(
        start=start_p,
        goal=goal_p,
        goal_proximity=0.3,
        state_validity_checker=state_validity_checker,
        max_iterations=1000,
        dominion=dominion,
        dq=0.2,
        p=0.5
    ) 
    raw_path = planner.compute_path(goal_p)
    if state_validity_checker.check_path([p[:2] for p in raw_path]):
        return raw_path
    return []