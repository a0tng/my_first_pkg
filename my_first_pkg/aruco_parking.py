#!/usr/bin/env python3

################################################################################
# Copyright 2023 ROBOTIS CO., LTD.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
################################################################################

# Hybrid ArUco Parking based on final_project + my_first_pkg-real strengths:
# - Clock-skew-immune TF freshness tracking (local monotonic time on TF change)
# - Step-and-pause left/right sweep search (eliminates motion blur on 2.5 cm markers)
# - Multi-frame median sampling of marker position & normal in odom frame
# - Bidirectional (forward + reverse) pre-parking approach to 0.42 m in front of marker
# - Center-first visual alignment (aligns to marker center, stops forward motion if > 6 deg off,
#   and micro-centers within 1 cm before 0.07 m extra move)

from enum import Enum
import math
import time

from geometry_msgs.msg import PointStamped, TransformStamped, Twist
from nav_msgs.msg import Odometry
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, qos_profile_sensor_data
from rclpy.time import Time
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import LaserScan
from std_msgs.msg import Bool, Int32
import tf2_ros


class ArUcoParking(Node):

    # 마커 정면 사전 정렬 지점 거리 [m] 및 최종 주차 정지 거리 [m]
    PRE_PARKING_DISTANCE = 0.42
    PARKING_DISTANCE = 0.20

    # 사전 정렬(Odom) 및 최종 시각 정렬 허용 오차
    PRE_POS_TOLERANCE = 0.035
    PRE_YAW_TOLERANCE = 0.06  # ~3.4 deg
    VISUAL_CENTER_TOLERANCE = 0.012  # 최종 정지 전 좌우 정밀 정렬 허용 [m] (1.2 cm)

    # 다중 프레임 샘플링 조건 (대각선 PnP 노이즈/반전 제거)
    SAMPLE_TARGET_COUNT = 7
    SAMPLE_MIN_COUNT = 3
    SAMPLE_TIMEOUT = 1.5

    # 속도 제한 (슬립 및 오도메트리 오차 최소화)
    MAX_LINEAR_SPEED = 0.12
    MAX_REVERSE_SPEED = 0.09
    MIN_LINEAR_SPEED = 0.04
    MAX_ANGULAR_SPEED = 0.45
    BACKUP_SPEED = -0.07
    SEARCH_ANGULAR_SPEED = 0.25

    # 좌우 스텝-정지 탐색 패턴: (방향 부호 +1=좌/-1=우, 회전 시간[s], 정지 대기[s])
    SEARCH_PATTERN = [
        (0, 0.0, 0.7),     # 제자리 정지 확인
        (1, 0.9, 0.7),     # 좌측 ~13도 회전 후 정지 확인
        (1, 0.9, 0.7),     # 좌측 ~26도 회전 후 정지 확인
        (-1, 2.7, 0.7),    # 우측 ~13도 위치로 이동 후 정지 확인
        (-1, 0.9, 0.7),    # 우측 ~26도 위치로 이동 후 정지 확인
    ]

    # 로컬 monotonic 기준 TF 및 LiDAR 유효 시간 [s] (PC-로봇 시계 오차 무관)
    TF_FRESH_LIMIT = 1.0
    LIDAR_FRESH_LIMIT = 0.7

    def __init__(self):
        super().__init__('aruco_parking')

        # 0.20 m 파킹 정지 후 그리퍼 작업 반경 확보를 위한 추가 이동 거리 [m] 및 속도 [m/s]
        self.declare_parameter('extra_distance', 0.07)
        self.declare_parameter('extra_speed', 0.05)
        self.extra_distance = float(self.get_parameter('extra_distance').value)
        self.extra_speed = float(self.get_parameter('extra_speed').value)

        self.sub_odom_robot = self.create_subscription(
            Odometry,
            '/odom',
            self.get_robot_odom,
            qos_profile=QoSProfile(depth=10),
        )
        self.sub_marker_id = self.create_subscription(
            Int32,
            '/target_marker_id',
            self.marker_id_callback,
            10,
        )
        self.sub_scan = self.create_subscription(
            LaserScan,
            '/scan',
            self.scan_callback,
            qos_profile_sensor_data,
        )

        self.pub_cmd_vel = self.create_publisher(
            Twist, '/cmd_vel', qos_profile=QoSProfile(depth=10)
        )
        self.pub_is_completed_parking = self.create_publisher(
            Bool, '/is_parking_completed', 10
        )
        self.pub_target_position = self.create_publisher(
            PointStamped, '/parking/target_position', 10
        )

        self.ParkingSequence = Enum(
            'ParkingSequence',
            'waiting search_marker sample_marker move_to_pre_goal '
            'align_to_marker visual_parking extra_move initialization',
        )

        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)
        self.tf_broadcaster = tf2_ros.TransformBroadcaster(self)

        self.scan_points = None
        self.scan_time = 0.0

        self.is_odom_received = False
        self.robot_2d_pose_x = 0.0
        self.robot_2d_pose_y = 0.0
        self.robot_2d_theta = 0.0

        self.set_init(log=False)

        self.timer = self.create_timer(0.1, self._run)
        self.get_logger().info('Hybrid ArUcoParking node ready (tight visual align)')

    # ---------------- 유틸리티 ----------------

    @staticmethod
    def unpack_tf(tf_msg):
        p = tf_msg.transform.translation
        q = tf_msg.transform.rotation
        pos = np.array([p.x, p.y, p.z], dtype=float)
        rot = Rotation.from_quat([q.x, q.y, q.z, q.w])
        return pos, rot

    @staticmethod
    def calc_dist(x1, y1, x2, y2):
        return math.hypot(x1 - x2, y1 - y2)

    def _record_and_check_marker_tf(self, raw_tf):
        """PC-로봇 시계 오차와 무관하게 TF 타임스탬프 갱신 여부로 신선도를 판단한다."""
        stamp_ns = Time.from_msg(raw_tf.header.stamp).nanoseconds
        now_mono = time.monotonic()

        if (
            self.initial_stale_stamp_ns is not None
            and stamp_ns == self.initial_stale_stamp_ns
        ):
            return False, stamp_ns

        if stamp_ns != self.last_seen_tf_stamp_ns:
            self.last_seen_tf_stamp_ns = stamp_ns
            self.last_seen_tf_mono = now_mono
            self.initial_stale_stamp_ns = None

        if self.last_seen_tf_mono is None:
            return False, stamp_ns

        fresh = (now_mono - self.last_seen_tf_mono) <= self.TF_FRESH_LIMIT
        return fresh, stamp_ns

    # ---------------- 콜백 ----------------

    def scan_callback(self, msg):
        ranges = np.asarray(msg.ranges)
        angles = msg.angle_min + np.arange(len(ranges)) * msg.angle_increment
        valid = (
            np.isfinite(ranges)
            & (ranges >= msg.range_min)
            & (ranges <= msg.range_max)
        )
        if not np.any(valid | np.isposinf(ranges)):
            self.scan_points = None
            return
        # URDF: LiDAR는 base_link보다 24mm 뒤에 위치
        x = ranges[valid] * np.cos(angles[valid]) - 0.024
        y = ranges[valid] * np.sin(angles[valid])
        self.scan_points = (x, y)
        self.scan_time = time.monotonic()

    def get_robot_odom(self, robot_odom_msg):
        self.is_odom_received = True
        q = robot_odom_msg.pose.pose.orientation
        r = Rotation.from_quat([q.x, q.y, q.z, q.w])
        self.robot_2d_pose_x = robot_odom_msg.pose.pose.position.x
        self.robot_2d_pose_y = robot_odom_msg.pose.pose.position.y
        self.robot_2d_theta = float(r.as_euler('xyz', degrees=False)[2])

    def marker_id_callback(self, msg):
        if msg.data == -1:
            self.fn_stop()
            if self.marker_frame is not None:
                self.set_init()
            return

        if msg.data is not None:
            self.fn_stop()
            self.set_init(log=False)
            self.target_marker_id = int(msg.data)
            self.marker_frame = f'ar_marker_{self.target_marker_id}'
            self.search_start_time = time.monotonic()
            self.search_step_idx = 0
            self.search_step_start = time.monotonic()

            try:
                old_tf = self.tf_buffer.lookup_transform(
                    'odom', self.marker_frame, Time()
                )
                self.initial_stale_stamp_ns = Time.from_msg(
                    old_tf.header.stamp
                ).nanoseconds
            except Exception:
                self.initial_stale_stamp_ns = None

            self.current_sequence = self.ParkingSequence.search_marker.value
            self.get_logger().info(
                f'Start hybrid parking sequence for {self.marker_frame}'
            )

    # ---------------- TF 조회 ----------------

    def get_robot_in_odom(self):
        try:
            tf_base = self.tf_buffer.lookup_transform('odom', 'base_link', Time())
            return self.unpack_tf(tf_base), tf_base.header.stamp
        except Exception:
            if not self.is_odom_received:
                return None, None
            pos = np.array([self.robot_2d_pose_x, self.robot_2d_pose_y, 0.0])
            rot = Rotation.from_euler('z', self.robot_2d_theta)
            return (pos, rot), self.get_clock().now().to_msg()

    def get_fresh_marker_in_odom(self):
        if self.marker_frame is None:
            return None
        try:
            raw = self.tf_buffer.lookup_transform('odom', self.marker_frame, Time())
        except Exception as e:
            self.last_tf_error = str(e)
            return None

        self.last_tf_error = None
        fresh, stamp_ns = self._record_and_check_marker_tf(raw)
        if not fresh:
            return None

        pos, rot = self.unpack_tf(raw)
        return pos, rot, stamp_ns

    def get_fresh_marker_in_base(self):
        if self.marker_frame is None:
            return None
        try:
            raw = self.tf_buffer.lookup_transform('base_link', self.marker_frame, Time())
        except Exception:
            return None

        fresh, stamp_ns = self._record_and_check_marker_tf(raw)
        if not fresh:
            return None

        pos, rot = self.unpack_tf(raw)
        return pos, rot, stamp_ns

    def get_marker_3d_point(self):
        if self.marker_frame is None:
            return None

        for frame_id in ('base_footprint', 'base_link'):
            try:
                trans = self.tf_buffer.lookup_transform(
                    frame_id, self.marker_frame, Time()
                )
                pt = PointStamped()
                pt.header.frame_id = frame_id
                pt.header.stamp = self.get_clock().now().to_msg()
                pt.point.x = trans.transform.translation.x
                pt.point.y = trans.transform.translation.y
                pt.point.z = trans.transform.translation.z
                self.last_marker_point = pt
                return pt
            except Exception:
                continue
        return None

    def publish_marker_target_position(self):
        pt = self.get_marker_3d_point()
        if pt is None:
            pt = self.last_marker_point

        if pt is not None:
            pt.header.stamp = self.get_clock().now().to_msg()
            self.pub_target_position.publish(pt)
            self.get_logger().info(
                f'Published /parking/target_position ({pt.header.frame_id}): '
                f'x={pt.point.x:.3f}, y={pt.point.y:.3f}, z={pt.point.z:.3f}'
            )
        else:
            self.get_logger().warn(
                'Failed to publish /parking/target_position: no valid TF'
            )

    def broadcast_locked_marker(self, stamp):
        if self.locked_pos is None or self.locked_rot is None:
            return
        out = TransformStamped()
        out.header.stamp = stamp
        out.header.frame_id = 'odom'
        out.child_frame_id = f'locked_ar_marker_{self.target_marker_id}'
        out.transform.translation.x = float(self.locked_pos[0])
        out.transform.translation.y = float(self.locked_pos[1])
        out.transform.translation.z = float(self.locked_pos[2])
        q = self.locked_rot.as_quat()
        out.transform.rotation.x = float(q[0])
        out.transform.rotation.y = float(q[1])
        out.transform.rotation.z = float(q[2])
        out.transform.rotation.w = float(q[3])
        self.tf_broadcaster.sendTransform(out)

    # ---------------- 마커 법선 추출 & 보정 ----------------

    @staticmethod
    def extract_normal_xy(rot, marker_pos, robot_pos):
        """회전 행렬의 +Z축에서 2D 법선을 직접 추출하고 로봇 쪽 방향을 선택한다."""
        n = rot.apply([0.0, 0.0, 1.0])[:2]
        length = float(np.linalg.norm(n))
        if length < 0.2:
            return None
        n = n / length
        if float(np.dot(robot_pos[:2] - marker_pos[:2], n)) < 0.0:
            n = -n
        return n

    def refine_locked_marker(self, robot_pos):
        """이동 중 신선한 마커가 보이면 위치(및 정면에 가까울 때 법선)를 부드럽게 보정한다."""
        res = self.get_fresh_marker_in_odom()
        if res is None:
            return
        pos, rot, stamp_ns = res
        if stamp_ns <= self.last_sample_stamp_ns:
            return
        self.last_sample_stamp_ns = stamp_ns

        if float(np.linalg.norm(pos - self.locked_pos)) <= 0.05:
            self.locked_pos = 0.80 * self.locked_pos + 0.20 * pos

            n_new = self.extract_normal_xy(rot, pos, robot_pos)
            if n_new is not None:
                view_vec = robot_pos[:2] - pos[:2]
                v_norm = float(np.linalg.norm(view_vec))
                if v_norm > 0.05 and float(np.dot(view_vec / v_norm, n_new)) > 0.7:
                    if float(np.dot(n_new, self.locked_normal)) > 0.85:
                        blended = 0.85 * self.locked_normal + 0.15 * n_new
                        self.locked_normal = blended / float(np.linalg.norm(blended))

        self.get_marker_3d_point()

    # ---------------- 메인 제어 루프 ----------------

    def _run(self):
        if self.marker_frame is None:
            return

        seq = self.current_sequence
        if seq == self.ParkingSequence.waiting.value:
            return

        base_data, base_stamp = self.get_robot_in_odom()
        if base_data is None:
            self.fn_stop()
            return
        robot_pos, robot_rot = base_data

        if self.locked_pos is not None:
            self.broadcast_locked_marker(base_stamp)

        if seq == self.ParkingSequence.search_marker.value:
            self.seq_search_marker()
        elif seq == self.ParkingSequence.sample_marker.value:
            self.seq_sample_marker(robot_pos)
        elif seq == self.ParkingSequence.move_to_pre_goal.value:
            self.refine_locked_marker(robot_pos)
            self.seq_move_to_pre_goal(robot_pos, robot_rot)
        elif seq == self.ParkingSequence.align_to_marker.value:
            self.refine_locked_marker(robot_pos)
            self.seq_align_to_marker(robot_pos, robot_rot)
        elif seq == self.ParkingSequence.visual_parking.value:
            self.seq_visual_parking(robot_pos, robot_rot)
        elif seq == self.ParkingSequence.extra_move.value:
            self.seq_extra_move(robot_pos)
        elif seq == self.ParkingSequence.initialization.value:
            self.fn_stop()
            self.get_logger().info('Parking and extra move completed')
            self.pub_parking_complete_msg()
            self.set_init()

    # ---------------- 단계별 시퀀스 ----------------

    def start_sampling(self):
        self.fn_stop()
        self.sample_start_time = time.monotonic()
        self.sample_positions = []
        self.sample_normals = []
        self.sample_rots = []
        self.last_sample_stamp_ns = 0
        self.move_reverse = False
        self.current_sequence = self.ParkingSequence.sample_marker.value

    def seq_search_marker(self):
        res = self.get_fresh_marker_in_odom()
        if res is not None:
            self.start_sampling()
            self.get_logger().info('Marker found; sampling pose for stability')
            return

        if self.last_tf_error is not None:
            self.get_logger().warn(
                f'Waiting for {self.marker_frame} TF: {self.last_tf_error}',
                throttle_duration_sec=2.0,
            )
        else:
            self.get_logger().warn(
                f'{self.marker_frame} TF exists but not updating yet',
                throttle_duration_sec=2.0,
            )

        now = time.monotonic()
        elapsed = now - self.search_step_start

        if self.search_step_idx < len(self.SEARCH_PATTERN):
            direction, turn_dur, pause_dur = self.SEARCH_PATTERN[self.search_step_idx]
        else:
            direction, turn_dur, pause_dur = (1, 1.0, 0.7)

        if elapsed < turn_dur:
            self.safe_publish(0.0, direction * self.SEARCH_ANGULAR_SPEED)
        elif elapsed < turn_dur + pause_dur:
            self.fn_stop()
        else:
            self.search_step_idx += 1
            self.search_step_start = now
            self.fn_stop()

    def seq_sample_marker(self, robot_pos):
        self.fn_stop()
        res = self.get_fresh_marker_in_odom()
        if res is not None:
            pos, rot, stamp_ns = res
            if stamp_ns > self.last_sample_stamp_ns:
                n = self.extract_normal_xy(rot, pos, robot_pos)
                if n is not None:
                    self.last_sample_stamp_ns = stamp_ns
                    self.sample_positions.append(pos)
                    self.sample_normals.append(n)
                    self.sample_rots.append(rot)
                    self.get_marker_3d_point()

        elapsed = time.monotonic() - self.sample_start_time
        enough = len(self.sample_positions) >= self.SAMPLE_TARGET_COUNT
        timed_out = (
            elapsed >= self.SAMPLE_TIMEOUT
            and len(self.sample_positions) >= self.SAMPLE_MIN_COUNT
        )

        if enough or timed_out:
            p_med = np.median(np.array(self.sample_positions), axis=0)
            n_med = np.median(np.array(self.sample_normals), axis=0)
            n_norm = float(np.linalg.norm(n_med))
            if n_norm < 1e-4:
                n_med = self.sample_normals[-1]
            else:
                n_med = n_med / n_norm

            self.locked_pos = p_med
            self.locked_normal = n_med
            self.locked_rot = self.sample_rots[len(self.sample_rots) // 2]

            rel_vec = robot_pos[:2] - self.locked_pos[:2]
            dist_m = float(np.linalg.norm(rel_vec))
            lateral_err = abs(
                rel_vec[0] * (-self.locked_normal[1])
                + rel_vec[1] * self.locked_normal[0]
            )
            if lateral_err < 0.035 and dist_m > self.PARKING_DISTANCE + 0.02:
                self.get_logger().info(
                    f'Already aligned (lateral={lateral_err:.3f}m); '
                    'proceeding to align_to_marker'
                )
                self.current_sequence = self.ParkingSequence.align_to_marker.value
            else:
                self.move_reverse = False
                self.get_logger().info(
                    f'Marker locked ({len(self.sample_positions)} samples, '
                    f'dist={dist_m:.2f}m, lateral={lateral_err:.2f}m); '
                    f'moving to pre-parking point ({self.PRE_PARKING_DISTANCE:.2f}m)'
                )
                self.current_sequence = self.ParkingSequence.move_to_pre_goal.value
        elif elapsed >= self.SAMPLE_TIMEOUT * 2.0:
            self.get_logger().warn('Sampling failed; returning to search_marker')
            self.search_start_time = time.monotonic()
            self.search_step_idx = 0
            self.search_step_start = time.monotonic()
            self.current_sequence = self.ParkingSequence.search_marker.value

    def seq_move_to_pre_goal(self, robot_pos, robot_rot):
        pre_goal = self.locked_pos[:2] + self.PRE_PARKING_DISTANCE * self.locked_normal
        rel = robot_rot.inv().apply(
            [pre_goal[0] - robot_pos[0], pre_goal[1] - robot_pos[1], 0.0]
        )
        dist = float(np.hypot(rel[0], rel[1]))

        if dist <= self.PRE_POS_TOLERANCE:
            self.fn_stop()
            self.move_reverse = False
            self.get_logger().info('Reached pre-parking point; aligning to marker')
            self.current_sequence = self.ParkingSequence.align_to_marker.value
            return

        heading = math.atan2(rel[1], rel[0])
        dist_to_marker = float(np.linalg.norm(self.locked_pos[:2] - robot_pos[:2]))

        if not self.move_reverse:
            if abs(heading) > math.radians(100.0) or (
                dist_to_marker < self.PRE_PARKING_DISTANCE - 0.03
                and abs(heading) > math.radians(75.0)
            ):
                self.move_reverse = True
                self.get_logger().info(
                    'Pre-goal behind/close; switching to reverse approach'
                )
        else:
            if abs(heading) < math.radians(70.0):
                self.move_reverse = False

        if self.move_reverse:
            back_heading = math.atan2(-rel[1], -rel[0])
            w = float(
                np.clip(
                    1.2 * back_heading,
                    -self.MAX_ANGULAR_SPEED,
                    self.MAX_ANGULAR_SPEED,
                )
            )
            if abs(back_heading) > 0.50:
                v = 0.0
            else:
                v_mag = float(
                    np.clip(
                        0.8 * dist, self.MIN_LINEAR_SPEED, self.MAX_REVERSE_SPEED
                    )
                )
                v = -v_mag * max(0.0, math.cos(back_heading))

            if not self.safe_publish(v, w):
                self.move_reverse = False
                w_fwd = float(
                    np.clip(
                        1.2 * heading,
                        -self.MAX_ANGULAR_SPEED,
                        self.MAX_ANGULAR_SPEED,
                    )
                )
                self.safe_publish(0.0, w_fwd)
            return

        w = float(
            np.clip(1.2 * heading, -self.MAX_ANGULAR_SPEED, self.MAX_ANGULAR_SPEED)
        )
        if abs(heading) > 0.45:
            v = 0.0
        else:
            v = float(
                np.clip(0.8 * dist, self.MIN_LINEAR_SPEED, self.MAX_LINEAR_SPEED)
            )
            v *= max(0.0, math.cos(heading))

        if not self.safe_publish(v, w):
            if not self.safe_publish(self.BACKUP_SPEED, 0.0):
                self.safe_publish(0.0, w)

    def seq_align_to_marker(self, robot_pos, robot_rot):
        """노이즈가 큰 법선 대신 실제 마커 중심(실시간 시각 우선, 폴백 odom)을 정면으로 조준한다."""
        fresh = self.get_fresh_marker_in_base()
        if fresh is not None:
            pos_b, _, _ = fresh
            yaw_error = math.atan2(float(pos_b[1]), float(pos_b[0]))
        else:
            rel_m = robot_rot.inv().apply(
                [
                    self.locked_pos[0] - robot_pos[0],
                    self.locked_pos[1] - robot_pos[1],
                    0.0,
                ]
            )
            yaw_error = math.atan2(float(rel_m[1]), float(rel_m[0]))

        if abs(yaw_error) <= self.PRE_YAW_TOLERANCE:
            self.fn_stop()
            self.visual_lost_since = None
            self.get_logger().info('Aligned directly to marker; starting visual parking')
            self.current_sequence = self.ParkingSequence.visual_parking.value
            return

        w = float(
            np.clip(1.4 * yaw_error, -self.MAX_ANGULAR_SPEED, self.MAX_ANGULAR_SPEED)
        )
        self.safe_publish(0.0, w)

    def seq_visual_parking(self, robot_pos, robot_rot):
        fresh = self.get_fresh_marker_in_base()
        is_fresh_visual = fresh is not None
        if is_fresh_visual:
            pos_b, _, _ = fresh
            mx, my = float(pos_b[0]), float(pos_b[1])
            self.visual_lost_since = None
            self.get_marker_3d_point()
        else:
            rel_m = robot_rot.inv().apply(
                [
                    self.locked_pos[0] - robot_pos[0],
                    self.locked_pos[1] - robot_pos[1],
                    0.0,
                ]
            )
            mx, my = float(rel_m[0]), float(rel_m[1])
            if self.visual_lost_since is None:
                self.visual_lost_since = time.monotonic()
            elif time.monotonic() - self.visual_lost_since > 2.0:
                self.get_logger().warn(
                    'Marker not visible during visual_parking; using locked odom pose',
                    throttle_duration_sec=2.0,
                )

        angle_err = math.atan2(my, mx)

        # 0.20 m 도달 시에도 좌우 중심이 1.2 cm 이내로 들어올 때까지 제자리 미세 정렬 후 완료
        if mx <= self.PARKING_DISTANCE:
            if is_fresh_visual and abs(my) > self.VISUAL_CENTER_TOLERANCE:
                w = float(np.clip(1.4 * angle_err, -0.35, 0.35))
                self.safe_publish(0.0, w)
                return

            self.fn_stop()
            self.publish_marker_target_position()
            self.extra_start_x = float(robot_pos[0])
            self.extra_start_y = float(robot_pos[1])
            self.get_logger().info(
                f'Finished parking ({self.PARKING_DISTANCE:.2f} m, y={my:+.3f} m); '
                'starting extra move'
            )
            self.current_sequence = self.ParkingSequence.extra_move.value
            return

        # 전진 중 각도 오차가 6도(0.10 rad) 이상이면 전진을 멈추고 먼저 중앙 정렬
        w = float(np.clip(1.4 * angle_err, -0.40, 0.40))
        if abs(angle_err) > 0.10:
            v = 0.0
        else:
            rem = max(0.0, mx - self.PARKING_DISTANCE)
            v = float(np.clip(0.55 * rem, self.MIN_LINEAR_SPEED, 0.09))
            v *= max(0.0, math.cos(angle_err))

        self.safe_publish(v, w)

    def seq_extra_move(self, robot_pos):
        target_dist = abs(self.extra_distance)
        if target_dist < 1e-4 or self.extra_start_x is None:
            self.fn_stop()
            self.current_sequence = self.ParkingSequence.initialization.value
            return

        moved = self.calc_dist(
            self.extra_start_x,
            self.extra_start_y,
            float(robot_pos[0]),
            float(robot_pos[1]),
        )
        if moved >= target_dist:
            self.fn_stop()
            self.get_logger().info('Finished extra move sequence')
            self.current_sequence = self.ParkingSequence.initialization.value
            return

        direction = 1.0 if self.extra_distance >= 0.0 else -1.0
        v = direction * abs(self.extra_speed)
        self.safe_publish(v, 0.0, front_dist=0.06)

    # ---------------- 속도 제어 및 충돌 방지 ----------------

    def safe_publish(self, v, w, front_dist=None):
        if (
            self.scan_points is None
            or time.monotonic() - self.scan_time > self.LIDAR_FRESH_LIMIT
        ):
            self.fn_stop()
            self.get_logger().warn('LiDAR unavailable', throttle_duration_sec=1.0)
            return False

        x, y = self.scan_points
        front = front_dist if front_dist is not None else 0.12
        rear = 0.217
        side = 0.173

        horizon = 0.25 if abs(v) < 1e-4 else 0.40

        for t in np.linspace(0.0, horizon, 5):
            theta = w * t
            if abs(w) > 1e-6:
                dx = (v / w) * math.sin(theta)
                dy = (v / w) * (1.0 - math.cos(theta))
            else:
                dx = v * t
                dy = 0.0

            px = x - dx
            py = y - dy
            rx = px * math.cos(theta) + py * math.sin(theta)
            ry = -px * math.sin(theta) + py * math.cos(theta)

            if v < -1e-4:
                collision = (rx >= -rear) & (rx <= 0.0) & (np.abs(ry) <= side)
            else:
                collision = (rx >= -rear) & (rx <= front) & (np.abs(ry) <= side)

            if np.any(collision):
                self.fn_stop()
                self.get_logger().info('Collision detected', throttle_duration_sec=1.0)
                return False

        twist = Twist()
        twist.linear.x = float(v)
        twist.angular.z = float(w)
        self.pub_cmd_vel.publish(twist)
        return True

    def fn_stop(self):
        self.pub_cmd_vel.publish(Twist())

    def pub_parking_complete_msg(self):
        msg = Bool()
        msg.data = True
        self.pub_is_completed_parking.publish(msg)

    def set_init(self, log=True):
        if log:
            self.get_logger().info('Initialize sequences')
        self.target_marker_id = None
        self.marker_frame = None
        self.last_marker_point = None
        self.search_start_time = 0.0
        self.search_step_idx = 0
        self.search_step_start = 0.0

        self.initial_stale_stamp_ns = None
        self.last_seen_tf_stamp_ns = None
        self.last_seen_tf_mono = None
        self.last_tf_error = None

        self.sample_start_time = 0.0
        self.sample_positions = []
        self.sample_normals = []
        self.sample_rots = []
        self.last_sample_stamp_ns = 0

        self.locked_pos = None
        self.locked_normal = None
        self.locked_rot = None
        self.visual_lost_since = None

        self.move_reverse = False

        self.extra_start_x = None
        self.extra_start_y = None

        self.current_sequence = self.ParkingSequence.waiting.value


def main(args=None):
    rclpy.init(args=args)
    node = ArUcoParking()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if rclpy.ok():
            node.fn_stop()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()