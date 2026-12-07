from enum import Enum
import math
import time

from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from sensor_msgs.msg import LaserScan
from rclpy.qos import qos_profile_sensor_data
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile
from scipy.spatial.transform import Rotation
from std_msgs.msg import Bool
from std_msgs.msg import Int32
import tf2_ros


class ArUcoParking(Node):

    def __init__(self):
        super().__init__('aruco_parking')

        self.sub_odom_robot = self.create_subscription(
            Odometry,
            '/odom',
            self.get_robot_odom,
            qos_profile=QoSProfile(depth=10)
        )

        self.sub_marker_id = self.create_subscription(
            Int32,
            '/target_marker_id',
            self.marker_id_callback,
            10
        )

        self.pub_cmd_vel = self.create_publisher(
            Twist,
            '/cmd_vel',
            qos_profile=QoSProfile(depth=10)
        )

        self.pub_is_completed_parking = self.create_publisher(
            Bool,
            '/is_parking_completed',
            10
        )

        self.ParkingSequence = Enum(
            'ParkingSequence',
            'waiting search_parking_lot align_direction move_nearby_parking_lot \
                parking retry stop initialization'
        )

        self.scan_points = None
        self.scan_time = 0.0

        self.sub_scan = self.create_subscription(
            LaserScan,
            '/scan',
            self.scan_callback,
            qos_profile_sensor_data
        )

        self.NearbySequence = Enum(
            'NearbySequence',
            'initial_turn go_straight turn_right parking'
        )

        self.target_marker_id = None
        self.marker_frame = None
        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)
        self.timer = self.create_timer(0.1, self.get_marker_odom)

        self.current_nearby_sequence = self.NearbySequence.initial_turn.value
        self.current_parking_sequence = self.ParkingSequence.waiting.value

        self.robot_2d_pose_x = .0
        self.robot_2d_pose_y = .0
        self.robot_2d_theta = .0
        self.marker_2d_pose_x = .0
        self.marker_2d_pose_y = .0
        self.marker_2d_theta = .0

        self.parking_distance_to_marker = 0.24

        self.previous_robot_2d_theta = .0
        self.total_robot_2d_theta = .0
        self.is_triggered = False

        self.is_sequence_finished = False
        self.is_parking_retried = False

        self.is_odom_received = False
        self.odom_time = 0.0
        self.odom_stamp_ns = 0
        self.recovery_start = None
        self.recovery_yaw = 0.0
        self.recovery_direction = 1.0
        self.recovery_attempts = 0
        self.recovery_phase = 0
        self.is_marker_pose_received = False

        self.timer = self.create_timer(0.1, self._run)

    def scan_callback(self, msg):
        ranges = np.array(msg.ranges)
        angles = (msg.angle_min + np.arange(len(ranges)) * msg.angle_increment) 
        valid = (np.isfinite(ranges)) & (ranges >= msg.range_min) & (ranges <= msg.range_max)
        if not np.any(valid | np.isposinf(ranges)):
            self.scan_points = None
            return
        x = ranges[valid] * np.cos(angles[valid]) - 0.024
        y = ranges[valid] * np.sin(angles[valid])
        self.scan_points = (x, y)
        self.scan_time = time.monotonic()

    def marker_id_callback(self, msg):
        if msg.data == -1:
            self.fn_stop()
            if self.marker_frame is not None:
                self.set_init()
            return
        if msg.data is not None:
            self.recovery_start = None
            self.recovery_attempts = 0
            self.recovery_phase = 0
            self.is_marker_pose_received = False
            self.target_marker_id = msg.data
            self.get_logger().info('Start parking sequence')
            self.marker_frame = f'ar_marker_{self.target_marker_id}'
            self.current_parking_sequence = self.ParkingSequence.search_parking_lot.value

    def get_robot_odom(self, robot_odom_msg):

        self.odom_time = time.monotonic()
        stamp = robot_odom_msg.header.stamp
        self.odom_stamp_ns = (stamp.sec * 10**9 + stamp.nanosec)

        if not self.is_odom_received:
            self.is_odom_received = True

        pose_x, pose_y, theta = self.get_2D_robot_pose(robot_odom_msg)

        self.robot_2d_pose_x = pose_x
        self.robot_2d_pose_y = pose_y
        self.robot_2d_theta = theta

        if (self.robot_2d_theta - self.previous_robot_2d_theta) > 5.:
            d_theta = (self.robot_2d_theta - self.previous_robot_2d_theta) - 2 * math.pi
        elif (self.robot_2d_theta - self.previous_robot_2d_theta) < -5.:
            d_theta = (self.robot_2d_theta - self.previous_robot_2d_theta) + 2 * math.pi
        else:
            d_theta = (self.robot_2d_theta - self.previous_robot_2d_theta)

        self.total_robot_2d_theta = self.total_robot_2d_theta + d_theta
        self.previous_robot_2d_theta = self.robot_2d_theta

        self.robot_2d_theta = self.total_robot_2d_theta

    def get_marker_odom(self):
        if self.marker_frame is None:
            return

        result = self.get_2D_marker_pose()
        if result is None:
            self.is_marker_pose_received = False
            return
        pose_x, pose_y, theta = result

        self.marker_2d_pose_x = pose_x
        self.marker_2d_pose_y = pose_y
        self.marker_2d_theta = theta - math.pi

        self.is_marker_pose_received = True

    def _run(self):

        if self.marker_frame is None:
            return

        seq = self.current_parking_sequence
        PS = self.ParkingSequence
        NS = self.NearbySequence

        # Parking 완료 처리
        if seq == PS.initialization.value:
            self.fn_parking()
            return

        # Virtual Marker 기존 방식 유지
        if self.target_marker_id == 200:
            if not self.is_marker_pose_received:
                self.fn_stop()
                return

            self.fn_parking()
            return

        # 실제 로봇 Odometry 유효성 확인
        odom_age = (
            self.get_clock().now().nanoseconds
            - self.odom_stamp_ns
        ) / 1e9

        if (
            not self.is_odom_received
            or time.monotonic() - self.odom_time > 0.5
            or not 0.0 <= odom_age <= 0.5
        ):
            self.fn_stop()
            return

        # 최초 마커 탐색
        if seq == PS.search_parking_lot.value:
            self.fn_parking()
            return

        # 중간 이동은 기존 Odometry 기반 동작 유지
        if seq == PS.move_nearby_parking_lot.value:

            needs_marker = (
                self.current_nearby_sequence
                == NS.initial_turn.value
                and not self.is_triggered
            )

            if not needs_marker:
                self.fn_parking()
                return

        # 마커 상실 시 재탐색
        if not self.is_marker_pose_received:
            self.recover_marker()
            return

        # 마커 재인식 성공
        if self.recovery_start is not None:
            self.fn_stop()
            self.recovery_start = None
            self.get_logger().info('Marker reacquired')
            return

        self.fn_parking()
        
    def recover_marker(self):

        now = time.monotonic()

        if self.recovery_start is None:

            self.fn_stop()

            if self.recovery_attempts >= 2:
                return

            self.recovery_attempts += 1
            self.recovery_start = now
            self.recovery_yaw = self.robot_2d_theta
            self.recovery_phase = 0

            self.recovery_direction = (
                1.0 if self.marker_2d_pose_y >= 0
                else -1.0
            )

            self.get_logger().warn(
                'Marker lost. Starting recovery.'
            )
            return

        elapsed = now - self.recovery_start

        # 재탐색 시간 제한
        if elapsed > 8.0:
            self.fn_stop()
            return

        # 일시적인 검출 실패에 대비해 잠시 정지
        if elapsed < 0.4:
            self.fn_stop()
            return

        delta = (
            self.robot_2d_theta - self.recovery_yaw
        ) * self.recovery_direction

        limit = math.radians(15)

        twist = Twist()
        twist.linear.x = 0.0

        # 마지막 마커 방향으로 탐색
        if self.recovery_phase == 0:

            if delta >= limit:
                self.recovery_phase = 1
                self.fn_stop()
                return

            twist.angular.z = (
                0.15 * self.recovery_direction
            )

        # 반대 방향으로 탐색
        else:

            if delta <= -limit:
                self.fn_stop()
                return

            twist.angular.z = (
                -0.15 * self.recovery_direction
            )

        # 기존 LiDAR 충돌 검사 적용
        self.safe_publish(twist)

    def fn_parking(self):
        if self.current_parking_sequence == self.ParkingSequence.search_parking_lot.value:
            self.is_sequence_finished = self.seq_find_goal()
            if self.is_sequence_finished:
                self.get_logger().info('Finished find goal sequence')
                self.is_sequence_finished = False
                self.current_parking_sequence = self.ParkingSequence.align_direction.value

        elif self.current_parking_sequence == self.ParkingSequence.align_direction.value:
            self.is_sequence_finished = self.seq_align_direction()
            if self.is_sequence_finished:
                self.get_logger().info('Finished align direction sequence')
                self.is_sequence_finished = False
                if self.target_marker_id == 200:
                    self.current_parking_sequence = self.ParkingSequence.parking.value
                else:
                    self.current_parking_sequence = self.ParkingSequence.move_nearby_parking_lot.value

        elif self.current_parking_sequence == self.ParkingSequence.move_nearby_parking_lot.value:
            self.is_sequence_finished = self.seq_move_nearby_parking_lot()
            if self.is_sequence_finished:
                self.get_logger().info('Finished move nearby parking lot sequence')
                self.is_sequence_finished = False
                self.current_parking_sequence = self.ParkingSequence.parking.value

        elif self.current_parking_sequence == self.ParkingSequence.parking.value:
            self.is_sequence_finished = self.seq_parking()
            if self.is_sequence_finished:
               self.is_sequence_finished = False
               self.get_logger().info('Finished parking sequence')
               self.current_parking_sequence = self.ParkingSequence.initialization.value

        elif self.current_parking_sequence == self.ParkingSequence.retry.value:
            self.is_sequence_finished = self.seq_retry_parking()
            if self.is_sequence_finished:
                self.get_logger().info('Start retry parking sequence')
                self.is_sequence_finished = False
                self.current_parking_sequence = self.ParkingSequence.align_direction.value

        elif self.current_parking_sequence == self.ParkingSequence.initialization.value:
            self.fn_stop()
            self.get_logger().info('--------------------')
            self.pub_parking_complete_msg()
            self.current_parking_sequence = self.ParkingSequence.initialization.value
            self.set_init()

    def seq_find_goal(self):
        if not self.is_marker_pose_received:
            self.desired_angle_turn = -0.3
            self.fn_turn(self.desired_angle_turn)
        else:
            self.fn_stop()
            return True

    def seq_align_direction(self):
        desired_angle_turn = -1. * math.atan2(self.marker_2d_pose_y - 0, self.marker_2d_pose_x - 0)
        self.fn_turn(desired_angle_turn)

        if abs(desired_angle_turn) < 0.05:
            self.fn_stop()
            return True
        else:
            return False

    def seq_move_nearby_parking_lot(self):
        if self.current_nearby_sequence == self.NearbySequence.initial_turn.value:
            if not self.is_triggered:
                self.is_triggered = True
                self.initial_robot_pose_theta = self.robot_2d_theta
                self.initial_robot_pose_x = self.robot_2d_pose_x
                self.initial_robot_pose_y = self.robot_2d_pose_y
                self.initial_marker_pose_theta = self.marker_2d_theta
                self.initial_marker_pose_x = self.marker_2d_pose_x

            if self.initial_marker_pose_theta < 0.0:
                desired_angle_turn = (math.pi / 2.0) + self.initial_marker_pose_theta - \
                    (self.robot_2d_theta - self.initial_robot_pose_theta)
            elif self.initial_marker_pose_theta > 0.0:
                desired_angle_turn = -(math.pi / 2.0) + self.initial_marker_pose_theta - \
                    (self.robot_2d_theta - self.initial_robot_pose_theta)
            else:
                desired_angle_turn = 0.0
            desired_angle_turn = -1. * desired_angle_turn

            self.fn_turn(desired_angle_turn)

            if abs(desired_angle_turn) < 0.05:
                self.fn_stop()
                self.current_nearby_sequence = self.NearbySequence.go_straight.value
                self.is_triggered = False

        elif self.current_nearby_sequence == self.NearbySequence.go_straight.value:
            dist_from_start = self.calculate_distance_points(
                self.initial_robot_pose_x, self.robot_2d_pose_x,
                self.initial_robot_pose_y, self.robot_2d_pose_y
            )

            desired_dist = self.initial_marker_pose_x * abs(
                math.cos((math.pi / 2.) - self.initial_marker_pose_theta))
            remained_dist = desired_dist - dist_from_start

            self.fn_go_straight()
            if remained_dist < 0.01:
                self.fn_stop()
                self.current_nearby_sequence = self.NearbySequence.turn_right.value

        elif self.current_nearby_sequence == self.NearbySequence.turn_right.value:
            if not self.is_triggered:
                self.is_triggered = True
                self.initial_robot_pose_theta = self.robot_2d_theta

            if self.initial_marker_pose_theta < 0.0:
                desired_angle_turn = -(math.pi / 2.0) + (
                    self.robot_2d_theta - self.initial_robot_pose_theta)
            elif self.initial_marker_pose_theta > 0.0:
                desired_angle_turn = (math.pi / 2.0) + (
                    self.robot_2d_theta - self.initial_robot_pose_theta)
            else:
                desired_angle_turn = 0.0

            self.fn_turn(desired_angle_turn)

            if abs(desired_angle_turn) < 0.05:
                self.fn_stop()
                self.current_nearby_sequence = self.NearbySequence.parking.value
                self.is_triggered = False
                return True

        return False

    def seq_parking(self):
       
        if not self.is_marker_pose_received:
            self.fn_stop()
            return False
        if abs(self.marker_2d_pose_x) <= self.parking_distance_to_marker:
            self.fn_stop()
            return True
        desired_angle_turn = math.atan2(
            self.marker_2d_pose_y,
            self.marker_2d_pose_x
        )

        self.fn_track_marker(-desired_angle_turn)
        return False

    def seq_retry_parking(self):
        desired_angle_turn = math.atan2(self.marker_2d_pose_y - 0, self.marker_2d_pose_x - 0)
        self.fn_go_back(desired_angle_turn)
        if abs(self.marker_2d_pose_x) > self.parking_distance_to_marker + 0.1:
            self.fn_stop()
            self.is_parking_retried = True
            return True
        else:
            return False

    def safe_publish(self, twist):
        if(self.scan_points is None or time.monotonic() - self.scan_time > 0.5):
            self.get_logger().warn('Stopped: Marker pose unavailable', throttle_duration_sec=1.0)
            self.fn_stop()
            return
        x, y = self.scan_points
        v = twist.linear.x
        w = twist.angular.z
        front = 0.10 + 0.02
        rear = 0.197 + 0.02
        side = 0.153 + 0.02
        for t in np.linspace(0.0, 0.4, 5):
            theta = w * t
            if abs(w) > 0.000001:
                dx = (v / w) * (math.sin(theta))
                dy = (v / w) * (1 - math.cos(theta))
            else:
                dx = v * t
                dy = 0.0
            px = x - dx
            py = y - dy
            rx = px * math.cos(theta) + py * math.sin(theta)
            ry = -px * math.sin(theta) + py * math.cos(theta)
            collision = ((rx >= -rear)&(rx <= front)&(np.abs(ry) <= side))
            if np.any(collision):
                self.fn_stop()
                self.get_logger().info('Collision detected', throttle_duration_sec=1.0)
                return
        self.pub_cmd_vel.publish(twist)
            
    def fn_stop(self):
        twist = Twist()
        twist.linear.x = 0.0
        twist.linear.y = 0.0
        twist.linear.z = 0.0
        twist.angular.x = 0.0
        twist.angular.y = 0.0
        twist.angular.z = 0.0
        self.pub_cmd_vel.publish(twist)

    def fn_turn(self, theta):
        Kp = 1.0
        angular_z = Kp * theta

        if abs(theta) >= 0.05:
            angular_z = math.copysign(max(0.08, min(abs(angular_z), 0.3)), angular_z)

        twist = Twist()
        twist.linear.x = 0.0
        twist.linear.y = 0.0
        twist.linear.z = 0.0
        twist.angular.x = 0.0
        twist.angular.y = 0.0
        twist.angular.z = -angular_z
        self.safe_publish(twist)

    def fn_go_straight(self):
        twist = Twist()
        twist.linear.x = 0.2
        twist.linear.y = 0.0
        twist.linear.z = 0.0
        twist.angular.x = 0.0
        twist.angular.y = 0.0
        twist.angular.z = 0.0
        self.safe_publish(twist)

    def fn_go_back(self, theta):
        Kp = 0.6

        angular_z = Kp * theta

        twist = Twist()
        twist.linear.x = -0.1
        twist.linear.y = 0.0
        twist.linear.z = 0.0
        twist.angular.x = 0.0
        twist.angular.y = 0.0
        twist.angular.z = -angular_z
        self.safe_publish(twist)

    def fn_track_marker(self, theta):
        Kp = 0.6

        angular_z = Kp * theta

        twist = Twist()
        twist.linear.x = 0.1
        twist.linear.y = 0.0
        twist.linear.z = 0.0
        twist.angular.x = 0.0
        twist.angular.y = 0.0
        twist.angular.z = -angular_z
        self.safe_publish(twist)

    def get_2D_robot_pose(self, robot_odom_msg):
        quaternion = (
            robot_odom_msg.pose.pose.orientation.x,
            robot_odom_msg.pose.pose.orientation.y,
            robot_odom_msg.pose.pose.orientation.z,
            robot_odom_msg.pose.pose.orientation.w)

        r = Rotation.from_quat(quaternion)
        euler_angles = r.as_euler('xyz', degrees=False)
        theta = euler_angles[2]

        theta = theta % (2 * np.pi)

        pose_x = robot_odom_msg.pose.pose.position.x
        pose_y = robot_odom_msg.pose.pose.position.y

        return pose_x, pose_y, theta

    def get_2D_marker_pose(self):
        try:
            trans = self.tf_buffer.lookup_transform(
                'base_link', self.marker_frame, rclpy.time.Time())
        except Exception as e:
            self.get_logger().warn(f'Marker TF error: {e}', throttle_duration_sec=2.0)
            return None

        stamp = trans.header.stamp
        age = (self.get_clock().now().nanoseconds - stamp.sec * 10**9 - stamp.nanosec) * 1e-9
        max_age = 1.0 if self.target_marker_id == 200 else 0.3
            
        if not 0.0 <= age <= max_age:
            return None
            

        quaternion = (
            trans.transform.rotation.x,
            trans.transform.rotation.y,
            trans.transform.rotation.z,
            trans.transform.rotation.w
        )

        rotation = Rotation.from_quat(quaternion)
        euler_angles = rotation.as_euler('xyz', degrees=False)
        theta = euler_angles[2]
        theta = theta + np.pi / 2.

        theta = theta % (2 * np.pi)

        pose_x = trans.transform.translation.x
        pose_y = trans.transform.translation.y

        return pose_x, pose_y, theta

    def calculate_distance_points(self, x1, x2, y1, y2):
        return math.sqrt((x1 - x2) ** 2. + (y1 - y2) ** 2.)

    def pub_parking_complete_msg(self):
        msg = Bool()
        msg.data = True
        self.pub_is_completed_parking.publish(msg)

    def set_init(self):
        self.get_logger().info('Initialize sequences')
        self.target_marker_id = None
        self.marker_frame = None
        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)

        self.current_nearby_sequence = self.NearbySequence.initial_turn.value
        self.current_parking_sequence = self.ParkingSequence.waiting.value

        self.robot_2d_pose_x = .0
        self.robot_2d_pose_y = .0
        self.robot_2d_theta = .0
        self.marker_2d_pose_x = .0
        self.marker_2d_pose_y = .0
        self.marker_2d_theta = .0

        self.previous_robot_2d_theta = .0
        self.total_robot_2d_theta = .0
        self.is_triggered = False

        self.is_sequence_finished = False
        self.is_parking_retried = False

        self.is_odom_received = False
        self.is_marker_pose_received = False



def main(args=None):
    rclpy.init(args=args)
    node = ArUcoParking()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
