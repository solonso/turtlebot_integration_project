#!/usr/bin/env python
import rospy
from hands_on_planning_project.srv import CheckPath, CheckPathResponse

class CheckPathService:
    def __init__(self, planner):
        self.planner = planner  # Reuse the existing planner
        self.service = rospy.Service('check_path_service', CheckPath, self.handle_check_path)
        rospy.loginfo("CheckPath service initialized with shared planner")

    def handle_check_path(self, req):
        """Use the shared planner to check path validity"""
        # Set temporary start/goal for validation
        nested_list = [[point.x, point.y] for point in req.path]
        response = self.planner.online_planner.svc.check_path(nested_list)
        # TODO: convert to map coords and then check validity
        return CheckPathResponse(response)
    
