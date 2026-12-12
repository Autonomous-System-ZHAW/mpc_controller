import time

import numpy as np
import rclpy
import yaml
import math

from . import globals
import time
from std_msgs.msg import Float64MultiArray

from ackermann_msgs.msg import AckermannDriveStamped
from geometry_msgs.msg import Point
from rclpy.node import Node
from rclpy.qos import (
    DurabilityPolicy,
    HistoryPolicy,
    QoSProfile,
    ReliabilityPolicy,
)
from visualization_msgs.msg import Marker

from rclpy.qos import qos_profile_sensor_data
from mpc_controller.MPC import MPC
from mpc_controller.model import ReferencePath, simple_bycicle_model
from nav_msgs.msg._odometry import Odometry
from geometry_msgs.msg import Point, TransformStamped
from tf2_ros import TransformBroadcaster
from rclpy.time import Time
from tf2_ros import Buffer, TransformListener
import os
from ament_index_python.packages import get_package_share_directory


class MPCNode(Node):
    def __init__(self):
        super().__init__("mpc")
        self.get_logger().info("MPC Node has been started.")

        self.waypoints = []
        self.reference_path = None
        self.vehicle = None
        self.controller = None
        self.x0 = None
        self.last_odom_time_stamp = None
        self.latest_odom_time = None
        self.latest_odom_dt = None
        self.mpc_period = 0.025
        self.last_callback_start = None
        self.world_to_odom = None
        self.max_speed = 1.0  # m/s, used for the speed profile and the command clip
        self.min_speed = 0.4  # m/s, used for the speed profile and the command clip

        self.load_from_yaml()
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        marker_qos = QoSProfile(
            depth=1,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            reliability=ReliabilityPolicy.RELIABLE,
            history=HistoryPolicy.KEEP_LAST,
        )

        self.current_waypoint_pub = self.create_publisher(
            Marker,
            "/debug/current_waypoint",
            marker_qos,
        )

        self.waypoint_pub = self.create_publisher(
            Marker,
            "/debug/waypoints",
            marker_qos,
        )

        self.timing_pub = self.create_publisher(Float64MultiArray, "/mpc/timing", 10)

        self.environment_setup()
        self.MPC_Problem_setup()

        self.set_initial_state()

        self.publish_waypoints()

        self.tf_broadcaster = TransformBroadcaster(self)

        self.odom_sub = self.create_subscription(
            Odometry,
            "/localization/odom",
            self.vehicle_state_callback,
            qos_profile_sensor_data,
        )

        self.mpc_timer = self.create_timer(
            self.mpc_period,
            self.mpc_callback,
        )

        self.ackermann_pub = self.create_publisher(
            AckermannDriveStamped,
            "/ackermann_cmd",
            10,
        )

    def vehicle_state_callback(self, msg: Odometry):
        """Update the vehicle state self.x0 = [x, y, psi, v, 0] in the World frame.

        Triggered by every /odom message:
        - pose (x, y, psi) from the odometry message (odom frame, fresh from physics),
            transformed into World with the fixed transform World -> odom (start pose)
        - speed v from the odometry message (forward speed in the car frame)
        - dt between two odometry messages
        """
        current_time = Time.from_msg(msg.header.stamp)

        if self.last_odom_time_stamp is None:
            self.last_odom_time_stamp = current_time
            return

        dt_odom = (current_time - self.last_odom_time_stamp).nanoseconds / 1e9
        self.last_odom_time_stamp = current_time

        # World -> odom is the start pose and never changes, so it is read from TF
        # only once and then kept
        if self.world_to_odom is None:
            try:
                tf = self.tf_buffer.lookup_transform("World", "odom", Time())
            except Exception as error:
                self.get_logger().warn(
                    f"no TF World -> odom yet: {error}", throttle_duration_sec=2.0
                )
                return
            self.world_to_odom = (
                tf.transform.translation.x,
                tf.transform.translation.y,
                self.yaw_from_quaternion(tf.transform.rotation),
            )
            self.get_logger().info(
                f"World -> odom: x={self.world_to_odom[0]:.3f} "
                f"y={self.world_to_odom[1]:.3f} yaw={self.world_to_odom[2]:.3f}"
            )

        odom_x, odom_y, odom_yaw = self.world_to_odom

        # car pose in the odom frame (from the odometry message)
        x_odom = msg.pose.pose.position.x
        y_odom = msg.pose.pose.position.y
        psi_odom = self.yaw_from_quaternion(msg.pose.pose.orientation)

        # transform the pose from odom into World: rotate by the odom yaw, then shift
        cos_yaw = math.cos(odom_yaw)
        sin_yaw = math.sin(odom_yaw)
        x_map = odom_x + cos_yaw * x_odom - sin_yaw * y_odom
        y_map = odom_y + sin_yaw * x_odom + cos_yaw * y_odom

        # add the angles and wrap the result to [-pi, pi]
        psi_sum = odom_yaw + psi_odom
        psi_map = math.atan2(math.sin(psi_sum), math.cos(psi_sum))

        # forward speed in the car frame (from the odometry message)
        velocity = msg.twist.twist.linear.x

        self.x0 = np.array([x_map, y_map, psi_map, velocity])

        self.latest_odom_dt = dt_odom
        self.latest_odom_time = self.get_clock().now()

    def yaw_from_quaternion(self, q):
        """Return the yaw angle of a quaternion.

        based on https://www.vcalc.com/wiki/quaternion-to-roll-pitch-yaw
        """
        siny_cosp = 2.0 * (q.w * q.z + q.x * q.y)
        cosy_cosp = 1.0 - 2.0 * (q.y**2 + q.z**2)
        return math.atan2(siny_cosp, cosy_cosp)

    def load_from_yaml(self):
        # waypoint files are installed with the package (setup.py data_files -> share/mpc_controller/config)
        config_dir = os.path.join(
            get_package_share_directory("mpc_controller"), "config"
        )
        # waypoint_file = os.path.join(config_dir, "waypoints-stage-2-track.yaml")
        waypoint_file = os.path.join(config_dir, "waypoints-stage-2-peanut-shaped.yaml")

        with open(waypoint_file, "r") as stream:
            data = yaml.full_load(stream)
            self.waypoints = data["waypoints"]  # -> list of [x, y] pairs

    def publish_waypoints(self):
        marker = Marker()

        marker.header.frame_id = "World"
        marker.header.stamp = self.get_clock().now().to_msg()

        marker.ns = "waypoints"
        marker.id = 0
        marker.type = Marker.POINTS
        marker.action = Marker.ADD

        marker.scale.x = 0.1
        marker.scale.y = 0.1

        marker.color.r = 1.0
        marker.color.g = 0.0
        marker.color.b = 0.0
        marker.color.a = 1.0

        # for x, y in self.waypoints:
        #     p = Point()
        #     p.x = float(x)
        #     p.y = float(y)
        #     p.z = 0.0

        #     marker.points.append(p)

        for waypoint in self.reference_path.waypoints:
            p = Point()
            p.x = float(waypoint.x)
            p.y = float(waypoint.y)
            p.z = 0.0
            marker.points.append(p)

        self.waypoint_pub.publish(marker)

    def publish_current_waypoint(self, current_x, current_y):
        marker = Marker()

        marker.header.frame_id = "World"
        marker.header.stamp = self.get_clock().now().to_msg()

        marker.ns = "current_waypoint"
        marker.id = 0
        marker.type = Marker.POINTS
        marker.action = Marker.ADD

        # Größe der Punkte
        marker.scale.x = 0.5
        marker.scale.y = 0.5

        # Rot
        marker.color.r = 1.0
        marker.color.g = 0.0
        marker.color.b = 0.0
        marker.color.a = 1.0

        p = Point()
        p.x = float(current_x)
        p.y = float(current_y)
        p.z = 0.0

        marker.points.append(p)

        self.current_waypoint_pub.publish(marker)

    def MPC_Problem_setup(
        self,
        ay_max=4.0,
        a_min=-1,
        a_max=1,
    ):
        """
        Get configured do-mpc modules.
        """

        # Model setup
        self.vehicle = simple_bycicle_model(
            # length=0.28,
            # width=0.14,
            length=0.26,
            width=0.17,
            reference_path=self.reference_path,
            Ts=0.08,
        )
        self.vehicle.model_setup()

        self.controller = MPC(self.vehicle)

        self.controller.constraints_setup()

        # Compute speed profile
        SpeedProfileConstraints = {
            "a_min": a_min,
            "a_max": a_max,
            "v_min": 0.1,
            "v_max": self.max_speed,
            "ay_max": ay_max,
        }

        self.vehicle.reference_path.compute_speed_profile(SpeedProfileConstraints)

    def environment_setup(self):
        path_resolution = 0.01

        # Create smoothed reference path
        self.reference_path = ReferencePath(
            self.waypoints,
            path_resolution,
            smoothing_distance=10,
            max_width=0.2,
            circular=True,
        )

    def set_initial_state(self):
        if self.x0 is None:
            return

        # Set initial state of the vehicle
        self.x0 = np.array(
            [
                self.vehicle.reference_path.waypoints[0].x,
                self.vehicle.reference_path.waypoints[0].y,
                self.vehicle.reference_path.waypoints[0].psi,
                0.3,
                0,
            ]
        )

        self.controller.mpc.x0 = self.x0

        self.controller.mpc.set_initial_guess()

    def find_closest_waypoint(self, x, y):
        min_distance = float("inf")
        closest_wp_id = 0

        for i, waypoint in enumerate(self.vehicle.reference_path.waypoints):
            distance = np.sqrt((waypoint.x - x) ** 2 + (waypoint.y - y) ** 2)
            if distance < min_distance:
                min_distance = distance
                closest_wp_id = i

        return closest_wp_id

    def mpc_callback(self):
        if self.x0 is None:
            return

        # t0: start of the callback, before the waypoint search
        t0 = time.perf_counter()

        # period_ms: time between two callbacks (shows if the timer falls behind)
        if self.last_callback_start is None:
            period_ms = 0.0
        else:
            period_ms = (t0 - self.last_callback_start) * 1000.0
        self.last_callback_start = t0

        # 1. which waypoint is the car closest to (index)
        closest_wp_id = self.find_closest_waypoint(self.x0[0], self.x0[1])

        # 2. translate index -> meters along the path
        sum_length = np.concatenate(
            ([0.0], np.cumsum(self.vehicle.reference_path.segment_lengths))
        )
        globals.s = sum_length[closest_wp_id]
        t1 = time.perf_counter()

        # 3. solve the MPC problem
        u, current_x, current_y = self.controller.get_control(self.x0)
        t2 = time.perf_counter()

        self.publish_current_waypoint(current_x, current_y)

        acc = float(u[0])
        delta = float(u[1])

        target_velocity = float(self.x0[3]) + acc * self.mpc_period
        target_velocity = float(
            np.clip(target_velocity, self.min_speed, self.max_speed)
        )

        ackermann_msg = AckermannDriveStamped()
        ackermann_msg.header.stamp = self.get_clock().now().to_msg()
        ackermann_msg.drive.speed = float(target_velocity)
        ackermann_msg.drive.acceleration = 0.0
        ackermann_msg.drive.steering_angle = delta
        self.ackermann_pub.publish(ackermann_msg)
        t3 = time.perf_counter()

        # timing: [solve_ms, period_ms, search_ms, rest_ms], published last
        search_ms = (t1 - t0) * 1000.0
        solve_ms = (t2 - t1) * 1000.0
        rest_ms = (t3 - t2) * 1000.0
        timing_msg = Float64MultiArray()
        timing_msg.data = [solve_ms, period_ms, search_ms, rest_ms]
        self.timing_pub.publish(timing_msg)


def main():
    rclpy.init()

    node = MPCNode()

    rclpy.spin(node)

    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
