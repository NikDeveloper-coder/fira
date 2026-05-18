#!/usr/bin/env python3

import rospy
import cv2
import numpy as np
import apriltag

from sensor_msgs.msg import Image
from geometry_msgs.msg import Twist
from cv_bridge import CvBridge

# ================= INIT =================
bridge = CvBridge()
pub = None
detector = apriltag.Detector()

prev_steering = 0.0


# ================= CALLBACK =================
def callback(msg):
    global pub, prev_steering

    frame = bridge.imgmsg_to_cv2(msg, "bgr8")
    frame = cv2.resize(frame, (640, 480))

    h, w = frame.shape[:2]

    # =========================================================
    # ================= APRILTAG DETECTION ====================
    # =========================================================
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    results = detector.detect(gray)

    for r in results:

        corners = r.corners

        ptA = (int(r.corner_pts[0][0]), int(r.corner_pts[0][1]))
        ptB = (int(r.corner_pts[1][0]), int(r.corner_pts[1][1]))
        ptC = (int(r.corner_pts[2][0]), int(r.corner_pts[2][1]))
        ptD = (int(r.corner_pts[3][0]), int(r.corner_pts[3][1]))

        cv2.line(frame, ptA, ptB, (0, 255, 0), 2)
        cv2.line(frame, ptB, ptC, (0, 255, 0), 2)
        cv2.line(frame, ptC, ptD, (0, 255, 0), 2)
        cv2.line(frame, ptD, ptA, (0, 255, 0), 2)

        cX, cY = int(r.center[0]), int(r.center[1])
        cv2.putText(frame, f"ID:{r.id}", (cX, cY),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

    # =========================================================
    # ================= PERSPECTIVE VIEW ======================
    # =========================================================
    tl = (120, 300)
    tr = (520, 300)
    bl = (60, 472)
    br = (580, 472)

    pts1 = np.float32([tl, bl, tr, br])
    pts2 = np.float32([[0, 0], [0, 480], [640, 0], [640, 480]])

    matrix = cv2.getPerspectiveTransform(pts1, pts2)
    transformed = cv2.warpPerspective(frame, matrix, (640, 480))

    # =========================================================
    # ================= LANE DETECTION ========================
    # =========================================================
    hsv = cv2.cvtColor(transformed, cv2.COLOR_BGR2HSV)

    lower = np.array([0, 0, 200])
    upper = np.array([255, 50, 255])

    mask = cv2.inRange(hsv, lower, upper)

    left_base = int(w * 0.50)
    right_base = int(w * 0.85)

    y = 472
    window = 40

    lx = []
    rx = []

    left_base_history = left_base
    right_base_history = right_base

    debug_mask = mask.copy()

    while y > 0:

        # LEFT
        lx1 = max(left_base_history - 80, 0)
        lx2 = min(left_base_history + 80, w)

        img_left = mask[y-window:y, lx1:lx2]
        contours, _ = cv2.findContours(img_left, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

        left_update = []

        for c in contours:
            M = cv2.moments(c)
            if M["m00"] != 0:
                cx = int(M["m10"] / M["m00"])
                real_x = lx1 + cx
                lx.append(real_x)
                left_update.append(real_x)

        if left_update:
            left_base_history = int(np.mean(left_update))
        else:
            left_base_history -= 10

        # RIGHT
        rx1 = max(right_base_history - 80, 0)
        rx2 = min(right_base_history + 80, w)

        img_right = mask[y-window:y, rx1:rx2]
        contours, _ = cv2.findContours(img_right, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

        right_update = []

        for c in contours:
            M = cv2.moments(c)
            if M["m00"] != 0:
                cx = int(M["m10"] / M["m00"])
                real_x = rx1 + cx
                rx.append(real_x)
                right_update.append(real_x)

        if right_update:
            right_base_history = int(np.mean(right_update))
        else:
            right_base_history += 10

        cv2.rectangle(debug_mask, (lx1, y), (lx2, y-window), 255, 1)
        cv2.rectangle(debug_mask, (rx1, y), (rx2, y-window), 255, 1)

        y -= window

    # =========================================================
    # ================= STEERING CONTROL ======================
    # =========================================================
    if lx and rx:
        lane_center = (lx[-1] + rx[-1]) / 2
    else:
        lane_center = w / 2

    center = w / 2
    error = center - lane_center

    steering = error * 0.0003
    steering = 0.7 * prev_steering + 0.3 * steering
    prev_steering = steering

    steering = max(-1.0, min(1.0, steering))

    cmd = Twist()

    if lx and rx:
        cmd.linear.x = 0.5
        cmd.angular.z = steering
    else:
        cmd.linear.x = 0.0
        cmd.angular.z = 0.0

    pub.publish(cmd)

    # =========================================================
    # ================= DISPLAY ===============================
    # =========================================================
    cv2.imshow("Frame + AprilTag", frame)
    cv2.imshow("Bird View", transformed)
    cv2.imshow("Mask", mask)
    cv2.imshow("Sliding Window", debug_mask)

    cv2.waitKey(1)


# ================= MAIN =================
if __name__ == "__main__":
    rospy.init_node("lane_apriltag_fusion")

    pub = rospy.Publisher(
        "/catvehicle/cmd_vel_safe",
        Twist,
        queue_size=10
    )

    rospy.Subscriber(
        "/catvehicle/camera_front/image_raw_front",
        Image,
        callback
    )

    rospy.spin()