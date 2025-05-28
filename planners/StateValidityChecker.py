import numpy as np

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

        for i in range(-radius_cells + 2 , radius_cells + 2):
            for j in range(-radius_cells + 2, radius_cells + 2):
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
