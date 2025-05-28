#!/usr/bin/env python
import rospy
import subprocess
import sys
import time

if __name__ == "__main__":
    rospy.init_node("delayed_launcher", anonymous=True)
    delay = rospy.get_param("~delay", 5)
    cmd = rospy.get_param("~command", "")
    if not cmd:
        rospy.logerr("No command provided to delayed_launcher")
        sys.exit(1)
    rospy.loginfo("Waiting for %s seconds before launching: %s", delay, cmd)
    time.sleep(delay)
    subprocess.Popen(cmd, shell=True)
