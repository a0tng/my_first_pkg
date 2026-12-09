
import math
import time

import numpy as np
import rclpy

from rclpy.node import Node
from rclpy.time import Time
from rclpy.qos import qos_profile_sensor_data

from geometry_msgs.msg import Twist, TransformStamped
from sensor_msgs.msg import LaserScan
from nav_msgs.msg import Odometry
from std_msgs.msg import Int32, Bool
from std_srvs.srv import SetBool, Trigger

from scipy.spatial.transform import Rotation
from scipy.spatial import cKDTree

from tf2_ros import (
    Buffer,
    TransformListener,
    TransformBroadcaster,
    TransformException
)


class ArUcoParking(Node):

    SEARCH_TIMEOUT = 3.0
    SEARCH_SWEEP_ANGLE = math.radians(15.0)
    SEARCH_SWEEP_SPEED = 0.25
    SEARCH_SWEEP_TOL = math.radians(2.0)
    SEARCH_SWEEP_DWELL = 0.5
    SEARCH_SWEEP_TIMEOUT = 12.0
    PARKING_TIMEOUT = 15.0
    PARKING_DISTANCE = 0.20
    VIRTUAL_PARKING_DISTANCE = 0.20
    LOCK_TIMEOUT = 20.0
    
    OBJECT_OFFSET = 0.08

    POSITION_TOLERANCE = 0.025
    ANGLE_TOLERANCE = 0.15

    LINEAR_SPEED = 0.10
    ANGULAR_SPEED = 0.5

    FORWARD_SPEED = 0.08  # maximum; slow near the distance target
    FORWARD_TIME = 2.0
    FORWARD_DISTANCE = 0.05
    S1_FORWARD_DISTANCE = 0.07
    S1_FORWARD_SPEED = 0.05
    FORWARD_DISTANCE_TOL = 0.005
    FORWARD_ODOM_MAX_AGE = 0.5

    # Forward 전용 충돌 설정 (기존 유효 제한값 유지)
    FORWARD_FRONT_MIN = 0.12
    FORWARD_LIDAR_MARGIN = 0.03
    FORWARD_PREDICTION_TIME = 0.4

    BACKUP_SPEED = -0.05
    BACKUP_TIME = 2.0
    
    LOCK_SAMPLE_COUNT = 3
    LOCK_SAMPLE_WAIT = 0.5
    LOCK_NORMAL_TOL = math.radians(20.0)

    def __init__(self):
        super().__init__('aruco_parking')

        self.tf = Buffer()
        self.listener = TransformListener(self.tf, self)
        self.broadcaster = TransformBroadcaster(self)

        self.vel = self.create_publisher(
            Twist, '/cmd_vel', 10
        )

        self.parking_done = self.create_publisher(
            Bool, '/is_parking_completed', 10
        )

        self.motion_done = self.create_publisher(
            Bool, '/parking_motion_done', 10
        )

        self.create_subscription(
            Int32, '/target_marker_id', self.select, 10
        )
        self.create_subscription(Int32, '/scenario1/target_marker_id', self.select_s1, 10)

        self.create_subscription(
            LaserScan, '/scan',
            self.scan_callback,
            qos_profile_sensor_data
        )

        self.create_service(
            SetBool, '/parking_motion', self.start_motion
        )

        self.create_service(
            Trigger, '/parking_stop', self.stop_service
        )

        self.mode = 'idle'
        self._s1_park = False
        self._s1_marker_stamp = None
        self._s1_odom_stamp = None
        self._s1_odom_seen = None
        self._s1_pre_decided = False
        self._s1_center_aligned = False
        self._s1_pre = None
        self._s1_visual = None
        self.target = None
        self.locked = None
        self.lock_samples = []
        self.lock_sample_stamp = -1
        self.last_seen = 0.0
        self.selected_stamp = 0

        self.search_end = 0.0
        self.search_origin_yaw = None
        self.search_leg = 0
        self.search_dwell_until = None
        self.search_turn_unresolved = False
        self.parking_end = 0.0

        self.motion_speed = 0.0
        self.motion_origin = None
        self.motion_duration = 0.0
        self.motion_end = None
        self.motion_last = None

        self.scan = None
        self.scan_stamp = None
        self.scan_received = 0.0
        self.scan_min = 0.0

        self.front_blocked = False
        self.blocked_points = None
        self.blocked_scan_ns = 0
        self.motion_requested_at = 0.0

        # Cache scan geometry and projected scan; rebuild only on new data.
        self._angle_key = None
        self._cos = self._sin = None
        self._scan_world = None
        self._scan_tree = None
        self._front_invalid = True
        self._s1_front_invalid = True
        self._s1_front_reason = 'no scan'
        self._front_invalid_reason = 'no scan'
        self._side_mask_key = self._side_mask = None
        self._s1_forward = False
        self._s1_ignore_lateral = True
        self._blocked_raw = None
        self._forward_tracked_ns = -1
        self._forward_base = None
        self._forward_pose = None
        self._forward_odom = None
        self._s1_encoder = None
        self._forward_last_cmd = 0.0
        self._motion_request_ns = 0
        self._forward_config = None
        self.create_subscription(Odometry, '/odom', self.forward_odom_callback,
                                 qos_profile_sensor_data)
        # These defaults are conservative candidates, NOT measured hardware limits.
        # A smaller blind-zone floor requires verified hardware, not merely this flag.
        self.declare_parameter('forward_ignore_lateral_unknown', True)
        self.declare_parameter('forward_calibrated', False)
        self.declare_parameter('forward_sensor_min', 0.16)
        self.declare_parameter('forward_front_extent', self.FORWARD_FRONT_MIN)
        self.declare_parameter('forward_clearance', self.FORWARD_LIDAR_MARGIN)
        self.declare_parameter('forward_stop_delay', 0.20)
        self.declare_parameter('forward_brake_decel', 0.30)

        self.create_service(SetBool, '/scenario1/parking_forward', self.start_s1_forward)
        self.create_timer(0.1, self.tick)

        self.get_logger().info('Parking controller ready')

    # ---------------- TF ----------------

    def s1_parking_clock(self):
        return self._s1_park and self.mode in ('search', 'park')

    def s1_marker_advanced(self, stamp):
        if stamp <= 0:
            return False
        if self._s1_marker_stamp is None:
            self._s1_marker_stamp = stamp
            return False  # no cached TF may satisfy a new selection
        if stamp <= self._s1_marker_stamp:
            return False
        self._s1_marker_stamp = stamp
        return True

    def s1_odom_fresh(self, stamp, limit):
        ns = Time.from_msg(stamp).nanoseconds
        now = time.monotonic()
        if ns <= 0:
            return False
        if self._s1_odom_stamp is None:
            self._s1_odom_stamp = ns
            return False  # require a second, advancing observation before motion
        if ns < self._s1_odom_stamp:
            return False
        if ns > self._s1_odom_stamp:
            self._s1_odom_stamp = ns
            self._s1_odom_seen = now
        return self._s1_odom_seen is not None and now-self._s1_odom_seen <= limit

    def fresh(self, stamp, limit=1.0):

        age = (
            self.get_clock().now().nanoseconds
            - Time.from_msg(stamp).nanoseconds
        ) / 1e9

        return -0.05 <= age <= limit

    @staticmethod
    def unpack(tf):

        p = tf.transform.translation
        q = tf.transform.rotation

        position = np.array([p.x, p.y, p.z])

        rotation = Rotation.from_quat([
            q.x, q.y, q.z, q.w
        ])

        return position, rotation

    # ---------------- LiDAR ----------------

    @staticmethod
    def s1_scan_quality(ranges, valid, full_scan, front, swept, sin_a, cos_a, rmin):
        if not full_scan:
            return True, 'incomplete scan'
        finite = np.isfinite(ranges)
        if np.any(front & (np.isneginf(ranges) | (finite & (ranges <= 0.0)))):
            return True, 'invalid near return'
        # Final ignores isolated missing bins; retain explicit close returns.
        if np.any(swept & finite & (ranges < max(rmin,0.16))):
            return True, 'near/under-range return'
        center = swept & (np.abs(sin_a) <= math.sin(math.radians(20.0)))
        if not np.any(center & valid & (ranges > 0.0)):
            return True, 'no measured central forward returns'
        return False, 'finite returns available'

    def scan_callback(self, msg):
        if (msg.header.frame_id.lstrip('/') != 'base_scan'
                or (not self.s1_parking_clock()
                    and not (self._s1_forward and self.mode == 'motion')
                    and not self.fresh(msg.header.stamp))):
            self.scan = None
            return
        ns = Time.from_msg(msg.header.stamp).nanoseconds
        if ns <= 0:
            self.scan = None
            return
        if self.scan_stamp is not None and ns <= Time.from_msg(self.scan_stamp).nanoseconds:
            return  # duplicates/out-of-order packets never replace newer observations
        rmin, rmax = float(msg.range_min), float(msg.range_max)
        if not (math.isfinite(rmin) and math.isfinite(rmax) and 0.0 <= rmin < rmax
                and math.isfinite(msg.angle_min) and math.isfinite(msg.angle_increment)
                and msg.angle_increment != 0.0):
            self.scan = None
            return
        ranges = np.asarray(msg.ranges, dtype=float)
        if ranges.size == 0:
            self.scan = None
            return
        key = (ranges.size, msg.angle_min, msg.angle_increment)
        if key != self._angle_key:
            angles = msg.angle_min + np.arange(ranges.size) * msg.angle_increment
            self._cos, self._sin = np.cos(angles), np.sin(angles)
            self._angle_key = key
        valid = np.isfinite(ranges) & (ranges >= rmin) & (ranges <= rmax)
        no_return = np.isposinf(ranges)
        if not np.any(valid | no_return):
            self.scan = None
            return
        # Do not interpret invalid/under-range frontal measurements as free space.
        # +inf remains the existing LaserScan no-return convention, not proof of clearance.
        # A partial scan must not be mistaken for 360-degree coverage.
        full_scan = abs(msg.angle_increment) * (ranges.size - 1) >= 2.0 * math.pi - 0.10
        front = self._cos > 0.0
        bad = front & ~(valid | no_return)
        self._front_invalid = not full_scan or bool(np.any(bad))
        # Cache ray membership on unchanged scan geometry. The front of the URDF
        # chassis is 0.069 m from base_link; use a wider strip (0.173 + 0.03 m)
        # and a rearward sensor offset of 0.024 m. This is a conservative nominal
        # straight-sweep mask, NOT a measured proof of blind-zone clearance.
        if self._side_mask_key != key:
            self._side_mask = front & (np.abs(self._sin) * (0.069 + 0.024)
                                       <= (0.173 + 0.03) * self._cos)
            self._side_mask_key = key
        too_near = np.isneginf(ranges) | (np.isfinite(ranges) & (ranges < rmin))
        # LDS-02 fills unsampled angular bins with NaN. Do not reject
        # an entire scenario-1 Forward scan for isolated missing bins.
        # Keep actual short returns, incomplete scans and large blind sectors blocked.
        self._s1_front_invalid, self._s1_front_reason = self.s1_scan_quality(
            ranges, valid, full_scan, front, self._side_mask,
            self._sin, self._cos, rmin)
        self._front_invalid_reason = ('incomplete scan' if not full_scan else
            'under-range return' if np.any(bad & too_near) else
            'unknown swept-front ray' if np.any(bad & self._side_mask) else
            'unknown lateral front ray' if np.any(bad) else 'valid')
        self.scan = (ranges[valid] * self._cos[valid] - 0.024,
                     ranges[valid] * self._sin[valid])
        self.scan_min = rmin
        self.scan_stamp = msg.header.stamp
        self.scan_received = time.monotonic()
        self._scan_world = self._scan_tree = None

    # ---------------- 속도 제어 ----------------

    def stop(self):

        self.vel.publish(Twist())

    def forward_odom_callback(self, msg):
        self.cache_s1_encoder(msg)
        # Cache only the newest measured twist; no TF or arrays in the callback.
        stamp = Time.from_msg(msg.header.stamp).nanoseconds
        if self._forward_odom is not None and stamp <= self._forward_odom[0]:
            return
        if msg.header.frame_id.lstrip('/') != 'odom' or msg.child_frame_id.lstrip('/') not in ('base_link', 'base_footprint'):
            self._forward_odom = (stamp, float('nan'), float('nan'), float('nan'))
            return
        t = msg.twist.twist
        self._forward_odom = (stamp, float(t.linear.x), float(t.linear.y), float(t.angular.z))

    def cache_s1_encoder(self, msg):
        # Separate scenario-1 pose cache: use actual encoder odometry, not TF.
        stamp = Time.from_msg(msg.header.stamp).nanoseconds
        if stamp <= 0:
            return
        previous = self._s1_encoder
        if previous is not None and stamp <= previous[0]:
            return
        pose, twist = msg.pose.pose, msg.twist.twist
        p, q = pose.position, pose.orientation
        values = (p.x, p.y, q.x, q.y, q.z, q.w,
                  twist.linear.x, twist.linear.y, twist.angular.z)
        valid = (msg.header.frame_id.lstrip('/') == 'odom'
                 and msg.child_frame_id.lstrip('/') in ('base_link', 'base_footprint')
                 and all(math.isfinite(v) for v in values)
                 and 0.9 <= math.sqrt(sum(v*v for v in values[2:6])) <= 1.1)
        if not valid:
            self._s1_encoder = (stamp, time.monotonic(), None)
            return
        yaw = Rotation.from_quat(values[2:6]).as_euler('xyz')[2]
        self._s1_encoder = (stamp, time.monotonic(),
                            (p.x, p.y, float(yaw), *values[6:]))

    def read_forward_config(self):
        calibrated = bool(self.get_parameter('forward_calibrated').value)
        names = ('forward_sensor_min', 'forward_front_extent', 'forward_clearance',
                 'forward_stop_delay', 'forward_brake_decel')
        values = [float(self.get_parameter(n).value) for n in names]
        bounds = ((0.02, 1.0), (0.05, 1.0), (0.03, 0.50), (0.05, 2.0), (0.05, 5.0))
        if not all(math.isfinite(v) and lo <= v <= hi for v, (lo, hi) in zip(values, bounds)):
            raise ValueError('Forward safety parameters invalid')
        sensor, extent, clearance, delay, decel = values
        if not calibrated:
            # No measured calibration: never reduce the old blind-zone/geometry floor
            # or the old 0.4 s prediction, and do not assume stronger brakes.
            sensor, extent = max(sensor, 0.16), max(extent, self.FORWARD_FRONT_MIN)
            delay, decel = max(delay, 0.20), min(decel, 0.30)
        return calibrated, sensor, extent, clearance, delay, decel

    @staticmethod
    def stopping_distance(speed, delay, decel):
        return speed * delay + speed * speed / (2.0 * decel)

    @staticmethod
    def stopping_speed(distance, delay, decel):
        if distance <= 0.0:
            return 0.0
        if math.isinf(distance):
            return float('inf')
        # Stable positive root of v*T + v^2/(2*a) <= distance.
        return (2.0 * decel * distance /
                (math.sqrt((decel * delay)**2 + 2.0 * decel * distance) + decel * delay))

    def points_to_odom(self, points, stamp):
        # Use acquisition-time TF, not current robot-relative point coordinates.
        tr = self.tf.lookup_transform('odom', 'base_link', Time.from_msg(stamp))
        p, rot = self.unpack(tr)
        matrix = rot.as_matrix()[:2, :2]
        result = points @ matrix.T + p[:2]
        if not np.all(np.isfinite(result)):
            raise ValueError('Nonfinite LiDAR transform')
        return result

    def scan_world(self):
        if self._scan_world is None:
            x, y = self.scan
            self._scan_world = self.points_to_odom(np.column_stack((x, y)), self.scan_stamp)
        return self._scan_world

    def remember_blocked(self, points):
        self.front_blocked = True
        self.blocked_points = None
        # Deferred projection avoids TF lookup on the collision-stop path.
        self._blocked_raw = (points.copy(), self.scan_stamp)
        self.blocked_scan_ns = Time.from_msg(self.scan_stamp).nanoseconds

    def match_blocked(self):
        if not self.front_blocked:
            return True
        ns = Time.from_msg(self.scan_stamp).nanoseconds
        if ns == self.blocked_scan_ns:
            return True  # checked once per new scan; start_motion requires a new scan
        if ns < self.blocked_scan_ns:
            return False
        try:
            if self.blocked_points is None:
                if self._blocked_raw is None:
                    return False
                points, stamp = self._blocked_raw
                self.blocked_points = self.points_to_odom(points, stamp)
            world = self.scan_world()
            if len(world) == 0 or len(self.blocked_points) == 0:
                return False
            if self._scan_tree is None:
                self._scan_tree = cKDTree(world)
            dist, idx = self._scan_tree.query(self.blocked_points, k=1,
                                              distance_upper_bound=0.03)
            if not np.all(np.isfinite(dist)):
                return False  # disappeared into blind zone or no longer matched
            self.blocked_points = world[np.unique(idx)].copy()
            self.blocked_scan_ns = ns
            self._blocked_raw = None
            return True
        except (TransformException, ValueError):
            return False

    def publish_forward(self, requested):
        """One straight swept corridor + braking-speed bound, not five pose projections."""
        def blocked(reason):
            self.stop()
            self.get_logger().warn(reason, throttle_duration_sec=1.0)
            return False

        if self.forward_scan_invalid():
            return blocked('Forward: invalid frontal LiDAR rays: ' + self.forward_scan_reason())
        odom = self._forward_odom
        now_ns = self.get_clock().now().nanoseconds
        if (odom is None or not 0 <= now_ns - odom[0] <= 500_000_000
                or not all(math.isfinite(v) for v in odom[1:])):
            return blocked('Forward: measured odometry twist unavailable')
        if abs(odom[3]) > 0.15 or abs(odom[2]) > 0.02 or odom[1] < -0.02:
            return blocked('Forward: non-straight base motion')
        if self._forward_pose is None or self._forward_config is None:
            return blocked('Forward: pose or safety config unavailable')
        if not self.match_blocked():
            return blocked('Forward: previous obstacle lost; no blind advance')
        try:
            world = self.scan_world()
            p, rot = self._forward_pose
            # Transform old scan to the current body frame: compensates ego-motion.
            xy = (world - p[:2]) @ rot.as_matrix()[:2, :2]
        except (TransformException, ValueError):
            return blocked('Forward: scan-time TF unavailable')
        calibrated, sensor, extent, clearance, delay, decel = self._forward_config
        front = max(extent + clearance, max(self.scan_min, sensor) - 0.024 + clearance)
        scan_age = max(0.0, (now_ns - Time.from_msg(self.scan_stamp).nanoseconds) / 1e9,
                       time.monotonic() - self.scan_received)
        reaction = delay + scan_age
        if not calibrated:
            reaction = max(reaction, self.FORWARD_PREDICTION_TIME)
        x, y = xy[:, 0], xy[:, 1]
        strip = np.abs(y) <= 0.173
        if np.any(strip & (x >= -0.217) & (x < 0.0)):
            return blocked('Forward: obstacle overlaps rear/side body envelope')
        ahead = strip & (x >= 0.0)
        nearest = float(np.min(x[ahead])) if np.any(ahead) else float('inf')
        available = nearest - front
        # Cache all nearby corridor returns for the next scan. Disappearance is a stop,
        # never permission to enter a LiDAR blind zone.
        ns = Time.from_msg(self.scan_stamp).nanoseconds
        if ns != self._forward_tracked_ns:
            near = ahead & (x <= front + 0.15)
            if np.any(near):
                self.front_blocked = True
                self.blocked_points = world[near].copy()
                self._blocked_raw = None
                self.blocked_scan_ns = ns
            else:
                self.front_blocked = False
                self.blocked_points = self._blocked_raw = None
            self._forward_tracked_ns = ns
        actual = max(math.hypot(odom[1], odom[2]), self._forward_last_cmd)
        if available <= 0.0 or self.stopping_distance(actual, reaction, decel) > available:
            return blocked(f'Forward: stop bound, obstacle={nearest:.3f}m floor={front:.3f}m')
        # Reserve one control interval plus possible scan-age growth before the
        # next tick. Otherwise a speed right at the bound can immediately fail
        # the current-speed check when clearance shrinks.
        allowed = self.stopping_speed(available, reaction + 0.20, decel)
        speed = min(requested, allowed)
        if speed < 0.015:
            return blocked('Forward: insufficient clearance for controlled crawl')
        cmd = Twist()
        cmd.linear.x = float(speed)
        self.vel.publish(cmd)
        self._forward_last_cmd = speed
        return True

    def s1_final_collision_publish(self, v, w, front_dist=None):
        if (self.scan is None or time.monotonic() - self.scan_received > 0.7
                or len(self.scan[0]) == 0):
            self.stop()
            self.get_logger().warn('LiDAR unavailable', throttle_duration_sec=1.0)
            return False

        x, y = self.scan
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
                # Preserve a real detected obstacle at a failed Parking.
                if self.mode == 'park' and np.any(collision & (rx >= 0.0)):
                    self.front_blocked = True
                self.stop()
                self.get_logger().info('Collision detected', throttle_duration_sec=1.0)
                return False

        twist = Twist()
        twist.linear.x = float(v)
        twist.angular.z = float(w)
        self.vel.publish(twist)
        return True

    def safe_publish(self, v, w):
        if self.s1_parking_clock():
            return self.s1_final_collision_publish(v, w)

        if (
            self.scan is None
            or self.scan_stamp is None
            or time.monotonic() - self.scan_received > 0.7
            or (not self.s1_parking_clock() and not self.fresh(self.scan_stamp))
        ):
            self.stop()
            self.get_logger().warn(
                'LiDAR unavailable',
                throttle_duration_sec=1.0
            )
            return False
        
        x, y = self.scan

        if self.mode == 'motion' and v > 0.0:
            if abs(w) > 1e-6:
                self.stop()
                return False
            return self.publish_forward(v)
        if v > 0.0 and not self.match_blocked():
            self.stop()
            self.get_logger().warn('Previous obstacle match lost', throttle_duration_sec=1.0)
            return False

        front, rear, side = 0.12, 0.217, 0.173
        if v > 0.0 or abs(w) > 0.001:
            front = max(front, max(self.scan_min, 0.16) - 0.024 + 0.03)
        for t in (0.0, 0.1, 0.2, 0.3, 0.4):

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

            collision = (
                (rx >= -rear)
                & (rx <= front)
                & (np.abs(ry) <= side)
            )

            if np.any(collision):

                # 전방 장애물이 검출된 경우
                # 다음 Forward에서도 기억한다.
               
                blocked = collision & (rx >= 0.0)

                if (
                    (v > 0.0 or abs(w) > 0.001)
                    and np.any(blocked)
                ):
                    self.remember_blocked(np.column_stack((x[blocked], y[blocked])))
                    
                self.stop()

                self.get_logger().warn(
                    'Collision detected',
                    throttle_duration_sec=1.0
                )

                return False

        cmd = Twist()

        cmd.linear.x = float(v)
        cmd.angular.z = float(w)

        self.vel.publish(cmd)

        return True

    # ---------------- 상태 관리 ----------------

    def finish(self, ok, reason):

        old_mode = self.mode

        self.stop()
        self.mode = 'idle'

        self.get_logger().info(
            f'{old_mode}: {reason}'
        )

        if old_mode in ('search', 'park'):
            self.parking_done.publish(Bool(data=ok))

        elif old_mode == 'motion':
            self.motion_done.publish(Bool(data=ok))

    def select_s1(self, msg):
        self.select(msg, scenario1=True)

    def select(self, msg, scenario1=False):

        if msg.data == -1:

            if self.mode != 'idle':
                self.finish(False, 'cancelled')
            else:
                self.stop()

            self._s1_park = False
            self._s1_pre = self._s1_visual = None
            self.target = None
            self.locked = None
            self.lock_samples.clear()
            self.lock_sample_stamp = -1
            return

        if self.mode != 'idle':
            return

        self._s1_park = scenario1 and msg.data != 200
        self._s1_pre_decided = False
        self._s1_center_aligned = False
        self._s1_pre = self._s1_visual = None
        self.target = msg.data
        self._s1_marker_stamp = None
        self._s1_odom_stamp = None
        self._s1_odom_seen = None
        if self._s1_park:
            try:
                old = self.tf.lookup_transform('odom', f'ar_marker_{self.target}', Time())
                self._s1_marker_stamp = Time.from_msg(old.header.stamp).nanoseconds
            except TransformException:
                pass
        self.search_origin_yaw = None
        self.search_leg = 0
        self.search_dwell_until = None
        self.search_turn_unresolved = False

        self.selected_stamp = (
            self.get_clock().now().nanoseconds
        )

        self.locked = None
        self.lock_samples.clear()
        self.lock_sample_stamp = -1
        self.last_seen = 0.0
        self.front_blocked = False
        self.blocked_points = None
        self.blocked_scan_ns = 0
        self._blocked_raw = None

        self.search_end = (
            time.monotonic() + self.SEARCH_TIMEOUT
        )

        self.mode = 'search'

        self.get_logger().info(
            f'Search marker {self.target}'
        )

    def stop_service(self, request, response):

        if self.mode != 'idle':
            self.finish(False, 'stop requested')
        else:
            self.stop()

        response.success = True
        response.message = 'Parking controller idle'

        return response

    # ---------------- 단순 전진 / 후진 ----------------

    def start_s1_forward(self, request, response):
        # Dedicated service keeps scenario 2 and manual Forward on their old path.
        if not request.data:
            response.success = False
            response.message = 'Scenario 1 service accepts Forward only'
            return response
        response = self.start_motion(request, response)
        if response.success:
            self._s1_forward = True
            self.motion_speed = self.S1_FORWARD_SPEED
            self._s1_prior_block = self.front_blocked
            self._s1_obstacle_bound = float('inf')
            self._s1_bound_scan = -1
            self._s1_ignore_lateral = bool(self.get_parameter('forward_ignore_lateral_unknown').value)
        return response

    def forward_scan_reason(self):
        return (self._s1_front_reason if self._s1_forward and self._s1_ignore_lateral
                else self._front_invalid_reason)

    def forward_scan_invalid(self):
        return (self._s1_front_invalid if self._s1_forward and self._s1_ignore_lateral
                else self._front_invalid)

    def start_motion(self, request, response):

        if self.mode != 'idle':
            response.success = False
            response.message = 'Parking busy'
            return response

        if request.data:

            if self.search_turn_unresolved:
                self.stop()
                response.success = False
                response.message = 'Search heading recovery unconfirmed'
                self.get_logger().warn(response.message)
                return response

            try:
                self._forward_config = self.read_forward_config()
            except (ValueError, TypeError) as e:
                self.stop()
                response.success = False
                response.message = str(e)
                return response
            self._forward_pose = self._forward_base = None
            self._forward_last_cmd = 0.0
            self._forward_tracked_ns = -1
            self.motion_speed = self.FORWARD_SPEED
            self.motion_duration = self.FORWARD_TIME

        else:

            self.motion_speed = self.BACKUP_SPEED
            self.motion_duration = self.BACKUP_TIME

        self.motion_end = None
        self.motion_last = None
        self.motion_origin = None
        self.motion_requested_at = time.monotonic()
        self._motion_request_ns = self.get_clock().now().nanoseconds
        self._s1_forward = False
        self.mode = 'motion'

        response.success = True
        response.message = 'Motion accepted'

        return response

    # ---------------- 마커 기억 ----------------

    def update_lock(self, base):

        if self.target is None:
            return None

        now = time.monotonic()

        try:

            raw = self.tf.lookup_transform(
                'odom',
                f'ar_marker_{self.target}',
                Time()
            )

            stamp = Time.from_msg(
                raw.header.stamp
            ).nanoseconds

            if (
                (self.s1_marker_advanced(stamp) if self._s1_park else
                 (self.fresh(raw.header.stamp) and stamp >= self.selected_stamp))
                and (
                    self.locked is None
                    or stamp > self.locked[2]
                )
            ):

                p, r = self.unpack(raw)

                
                if self.locked is None:

                    n = r.apply([0.0, 0.0, 1.0])[:2]
                    length = np.linalg.norm(n)

                    if (
                        length > 0.2
                        and np.all(np.isfinite(p))
                        and stamp > self.lock_sample_stamp
                    ):
                        n /= length
                        b, _ = self.unpack(base)

                        if np.dot(b[:2] - p[:2], n) < 0:
                            n = -n

                        self.lock_sample_stamp = stamp

                        # Virtual Marker는 기존 방식 유지
                        if self.target == 200:
                            self.locked = (p, r, stamp, n)
                            self.last_seen = now

                        else:
                            self.lock_samples.append(
                                (p.copy(), r, stamp, n.copy(), now)
                            )

                else:

                    old_p, old_r, _, old_n = self.locked

                    if np.linalg.norm(p - old_p) <= 0.04:

                        if self._s1_park:
                            self._s1_visual = (p.copy(), now)
                        p = 0.7 * old_p + 0.3 * p

                        self.locked = (
                            p, old_r, stamp, old_n
                        )

                        self.last_seen = now

        except (TransformException, ValueError):
            pass
            
        # 최초 방향값 안정화
        if self.locked is None and self.lock_samples:

            elapsed = now - self.lock_samples[0][4]

            if (
                len(self.lock_samples) >= self.LOCK_SAMPLE_COUNT
                or elapsed >= self.LOCK_SAMPLE_WAIT
                or now >= (
                    self.search_end
                    + (self.SEARCH_SWEEP_TIMEOUT
                       if self.search_origin_yaw is not None else 0.0)
                    - 0.15
                )
            ):

                samples = self.lock_samples

                normals = np.array([
                    s[3] for s in samples
                ])

                # 다른 방향값들과 가장 가까운 관측 선택
                angles = np.arccos(
                    np.clip(
                        normals @ normals.T,
                        -1.0, 1.0
                    )
                )

                center = int(
                    np.argmin(np.sum(angles, axis=1))
                )

                # 크게 벗어나는 방향값 제외
                valid = [
                    s for i, s in enumerate(samples)
                    if angles[center, i] <= self.LOCK_NORMAL_TOL
                ]

                n = np.mean(
                    [s[3] for s in valid],
                    axis=0
                )

                n /= np.linalg.norm(n)

                p = np.median(
                    [s[0] for s in valid],
                    axis=0
                )

                ref = samples[center]

                # 평균 법선과 저장 회전값의 방향 변화 일치
                delta_yaw = math.atan2(
                    ref[3][0] * n[1] - ref[3][1] * n[0],
                    np.dot(ref[3], n)
                )

                r = Rotation.from_rotvec(
                    [0.0, 0.0, delta_yaw]
                ) * ref[1]

                stamp = max(s[2] for s in samples)

                self.locked = (p, r, stamp, n)
                self.last_seen = max(s[4] for s in valid)

                self.get_logger().info(
                    f'Marker {self.target} locked: '
                    f'{len(valid)}/{len(samples)} samples'
                )

                self.lock_samples.clear()

        if (
            self.locked is None
            or now - self.last_seen > self.LOCK_TIMEOUT
        ):
            return None

        p, r, _, n = self.locked

        # 기억한 마커를 별도의 TF로 제공
        out = TransformStamped()

        out.header.stamp = base.header.stamp
        out.header.frame_id = 'odom'

        out.child_frame_id = (
            f'locked_ar_marker_{self.target}'
        )

        (
            out.transform.translation.x,
            out.transform.translation.y,
            out.transform.translation.z
        ) = map(float, p)

        (
            out.transform.rotation.x,
            out.transform.rotation.y,
            out.transform.rotation.z,
            out.transform.rotation.w
        ) = map(float, r.as_quat())

        self.broadcaster.sendTransform(out)

        # 실제 ArUco 마커에 연결된 물체 위치
        # Virtual Marker 200에는 이 보정을 적용하지 않는다.
        if self.target != 200:

            object_position = p.copy()

            object_position[:2] -= (
                self.OBJECT_OFFSET * n
            )

            object_tf = TransformStamped()

            object_tf.header.stamp = base.header.stamp
            object_tf.header.frame_id = 'odom'

            object_tf.child_frame_id = (
                f'locked_object_{self.target}'
            )

            (
                object_tf.transform.translation.x,
                object_tf.transform.translation.y,
                object_tf.transform.translation.z
            ) = map(float, object_position)

            (
                object_tf.transform.rotation.x,
                object_tf.transform.rotation.y,
                object_tf.transform.rotation.z,
                object_tf.transform.rotation.w
            ) = map(float, r.as_quat())

            self.broadcaster.sendTransform(object_tf)

        return p, n

    # ---------------- 최초 인식 실패 후 제한 탐색 ----------------

    def search_sweep_tick(self, base, now):

        _, rot = self.unpack(base)
        axis = rot.apply([1.0, 0.0, 0.0])
        yaw = math.atan2(axis[1], axis[0])

        if self.search_origin_yaw is None:
            self.search_origin_yaw = yaw
            self.search_turn_unresolved = True
            self.get_logger().info('Initial search failed: +/-15 deg sweep')

        # 관측이 들어오면 정지하여 기존 lock 필터가 완료되도록 대기
        if self.lock_samples:
            self.stop()
            self.search_dwell_until = None
            return

        offsets = (self.SEARCH_SWEEP_ANGLE,
                   -self.SEARCH_SWEEP_ANGLE, 0.0)
        target = self.search_origin_yaw + offsets[self.search_leg]
        error = math.atan2(math.sin(target - yaw), math.cos(target - yaw))

        if abs(error) <= self.SEARCH_SWEEP_TOL:
            self.stop()

            if self.search_dwell_until is None:
                self.search_dwell_until = now + self.SEARCH_SWEEP_DWELL
                return

            if now >= self.search_dwell_until:
                self.search_leg += 1
                self.search_dwell_until = None

                if self.search_leg == len(offsets):
                    self.search_turn_unresolved = False
                    self.finish(False, 'Marker not found after sweep')
            return

        self.search_dwell_until = None
        w = float(np.clip(error,
                          -self.SEARCH_SWEEP_SPEED,
                          self.SEARCH_SWEEP_SPEED))

        if not self.safe_publish(0.0, w):
            self.finish(False, 'Search sweep blocked')

    def forward_progress(self):
        """Signed encoder-odom displacement along initial heading; metres."""
        base = self.tf.lookup_transform('odom', 'base_link', Time())
        if not self.fresh(base.header.stamp, self.FORWARD_ODOM_MAX_AGE):
            raise ValueError('Forward odometry stale')
        p, rot = self.unpack(base)
        self._forward_base, self._forward_pose = base, (p, rot)
        axis = rot.apply([1.0, 0.0, 0.0])[:2]
        length = np.linalg.norm(axis)
        if not np.all(np.isfinite(p)) or not np.isfinite(length) or length < 0.2:
            raise ValueError('Forward odometry invalid')
        if self.motion_origin is None:
            self.motion_origin = (p[:2].copy(), axis / length)
        origin, direction = self.motion_origin
        return float(np.dot(p[:2] - origin, direction))

    # ---------------- 메인 제어 루프 ----------------

    def s1_pre_candidate(self, p, n, b, rot, remaining):
        # Distances in metres. n points outward from marker toward robot.
        offset = b[:2] - p[:2]
        axial = float(np.dot(offset, n))
        lateral = abs(float(np.dot(offset, [-n[1], n[0]])))
        if lateral <= 0.035 or axial < 0.455:
            return None
        pre = p[:2] + 0.42 * n
        final = p[:2] + self.PARKING_DISTANCE * n
        rel = rot.inv().apply([pre[0]-b[0], pre[1]-b[1], 0.0])
        if rel[0] <= 0.0 or math.hypot(rel[0], rel[1]) <= 0.035:
            return None
        # Nominal planning heuristic only, not a guaranteed arrival time.
        estimate = (np.linalg.norm(pre-b[:2]) + np.linalg.norm(final-pre)) / 0.06 + 3.0
        if not math.isfinite(estimate) or remaining < estimate:
            return None
        return pre.copy()

    def s1_final_visual_parking(self, p, b, rot, now):
        fresh = (self._s1_visual is not None
                 and 0.0 <= now - self._s1_visual[1] <= 1.0)
        marker = self._s1_visual[0] if fresh else p
        rel = rot.inv().apply([marker[0]-b[0], marker[1]-b[1], 0.0])
        mx, my = float(rel[0]), float(rel[1])
        if not (math.isfinite(mx) and math.isfinite(my)) or mx <= 0.0:
            self.finish(False, 'Parking marker invalid or behind')
            return
        angle_err = math.atan2(my, mx)

        # Final: one center-alignment stage, never restart it.
        if not self._s1_center_aligned:
            if abs(angle_err) <= 0.06:
                self.stop()
                self._s1_center_aligned = True
                self.get_logger().info('S1 aligned to marker; visual parking')
                return
            v = 0.0
            w = float(np.clip(1.4 * angle_err, -0.45, 0.45))
        elif mx <= self.PARKING_DISTANCE:
            # Final's small in-place center correction, not a backup/retry.
            if fresh and abs(my) > 0.012:
                v = 0.0
                w = float(np.clip(1.4 * angle_err, -0.35, 0.35))
            else:
                self.finish(True, f'Parking completed: x={mx:.3f}m, y={my:+.3f}m')
                return
        else:
            w = float(np.clip(1.4 * angle_err, -0.40, 0.40))
            if abs(angle_err) > 0.10:
                v = 0.0
            else:
                rem = max(0.0, mx - self.PARKING_DISTANCE)
                v = float(np.clip(0.55 * rem, 0.04, 0.09))
                v *= max(0.0, math.cos(angle_err))
        if not self.safe_publish(v, w):
            self.finish(False, 'Parking blocked')

    def tick_s1_forward(self, now):
        odom = self._s1_encoder
        if now - self.motion_requested_at >= 4.0:
            self.finish(False, 'S1 Forward timed out; continue after stop')
            return
        if (odom is None or odom[2] is None
                or now-odom[1] > 0.7 or self.scan is None
                or now-self.scan_received > 0.7 or len(self.scan[0]) == 0):
            self.stop()
            if self.motion_end is not None or now-self.motion_requested_at > 1.5:
                self.finish(False, 'S1 Forward: encoder or LiDAR unavailable')
            return
        if odom[1] <= self.motion_requested_at or self.scan_received <= self.motion_requested_at:
            self.stop()
            return
        px, py, yaw, vx, vy, wz = odom[2]
        if self.motion_origin is None:
            self.motion_origin = (np.array([px, py]), np.array([math.cos(yaw), math.sin(yaw)]))
        origin, direction = self.motion_origin
        delta = np.array([px, py]) - origin
        moved = math.hypot(float(delta[0]), float(delta[1]))
        if moved >= self.S1_FORWARD_DISTANCE:
            self.finish(True, f'S1 Forward complete: {moved:.3f}m')
            return
        if self._s1_prior_block:
            self.finish(False, 'S1 Forward: previous Parking obstacle; continue after stop')
            return

        # Final's 6 cm would be inside this robot's 6.9 cm front body.
        # Use 10 cm (6.9 cm + approximately 3 cm clearance) in base_link.
        # No 16.6 cm sensor-range floor; retain the closest observed obstacle
        # bound so that a disappearing close object does not become free space.
        front = 0.10
        x, y = self.scan
        ahead = (np.abs(y) <= 0.173) & (x >= 0.0)
        nearest = float(np.min(x[ahead])) if np.any(ahead) else float('inf')
        progress = max(0.0, float(np.dot(delta, direction)))
        if nearest <= 0.316:
            self._s1_obstacle_bound = min(self._s1_obstacle_bound, nearest + progress)
        nearest = min(nearest, self._s1_obstacle_bound - progress)
        v = self.S1_FORWARD_SPEED
        _, _, _, _, delay, decel = self._forward_config
        actual = max(v, math.hypot(vx, vy))
        horizon = max(0.4, delay + max(now-self.scan_received, now-odom[1]))
        stop_dist = self.stopping_distance(actual, horizon, decel)
        if nearest <= front + stop_dist:
            self.finish(False, 'S1 Forward: collision clearance reached; continue after stop')
            return
        if not self.s1_final_collision_publish(v, 0.0, front_dist=front):
            self.finish(False, 'S1 Forward: collision or LiDAR unavailable')
            return
        if self.motion_end is None:
            self.motion_end = now + 3.0
        self.motion_last = now

    def tick(self):

        now = time.monotonic()

        # Real and virtual markers share a single bounded search.
        if self.mode == 'search':
            if now >= self.search_end + self.SEARCH_SWEEP_TIMEOUT:
                self.finish(False, 'Search sweep timeout')
                return

        # Parking 시간제한
        if (
            self.mode == 'park'
            and now >= self.parking_end
        ):
            self.finish(False, 'Parking timeout')
            return

        # Scenario 1 uses direct encoder position and local LiDAR.
        if self.mode == 'motion' and self._s1_forward:
            self.tick_s1_forward(now)
            return

        # Forward / Backup (legacy path)
        if self.mode == 'motion':
            
            # Require a scan acquired after the request, and after any remembered
            # blockage. Wait at rest for scan-time TF, never inside a TF callback.
            if self.motion_speed > 0.0 and self.motion_end is None:
                ready = False
                if self.scan is not None and self.scan_stamp is not None:
                    scan_ns = Time.from_msg(self.scan_stamp).nanoseconds
                    ready = (scan_ns > max(self._motion_request_ns, self.blocked_scan_ns)
                             and time.monotonic() - self.scan_received <= 0.7
                             and self.fresh(self.scan_stamp))
                    if ready and self._s1_forward and self.forward_scan_invalid():
                        ready = False  # transient invalid first scan: wait at rest, bounded
                    if ready:
                        try:
                            self.scan_world()
                        except (TransformException, ValueError):
                            ready = False
                if not ready:
                    self.stop()
                    if now - self.motion_requested_at > 0.7:
                        self.finish(False, 'Fresh valid LiDAR/scan-time TF unavailable: ' + self.forward_scan_reason())
                    return

            # Real and virtual Forward use measured displacement, max 2 s.
            progress = None
            target_distance = (self.S1_FORWARD_DISTANCE if self._s1_forward
                               else self.FORWARD_DISTANCE)
            if self.motion_speed > 0.0:
                try:
                    progress = self.forward_progress()
                except (TransformException, ValueError):
                    self.finish(False, 'Forward odometry unavailable')
                    return

                if progress >= target_distance:
                    self.finish(True, f'Forward distance reached: {progress:.3f}m')
                    return

            if (
                self.motion_end is not None
                and now >= self.motion_end
            ):
                ok = (
                    self.motion_last is not None
                    and now - self.motion_last <= 0.5
                )

                if progress is not None:
                    ok = ok and progress >= (
                        target_distance - self.FORWARD_DISTANCE_TOL
                    )
                    self.finish(ok, f'Forward time ended: {progress:.3f}m')
                else:
                    self.finish(ok, 'Timed motion ended')
                return

            if (
                self.motion_last is not None
                and now - self.motion_last > 0.5
            ):
                self.finish(False, 'Command interrupted')
                return

            # Taper speed near the distance target, preserving all collision gates.
            speed = self.motion_speed
            if progress is not None:
                remaining = max(0.0, target_distance - progress)
                speed = min(speed, max(0.03, 2.0 * remaining))
            if not self.safe_publish(speed, 0.0):
                self.finish(False, 'Motion blocked')
                return

            if self.motion_end is None:
                self.motion_end = now + self.motion_duration

            self.motion_last = now

        if self.mode == 'idle' and self.target is None:
            return

        # 최신 로봇 위치
        try:

            base = (self._forward_base if self.mode == 'motion' and
                    self.motion_speed > 0.0 and self._forward_base is not None else
                    self.tf.lookup_transform('odom', 'base_link', Time()))

            age_limit = (0.5 if self.mode == 'search' and
                         self.search_origin_yaw is not None else 1.0)
            if self._s1_park and self.mode != 'motion':
                base_fresh = self.s1_odom_fresh(base.header.stamp, age_limit)
            else:
                base_fresh = self.fresh(base.header.stamp, age_limit)
            if not base_fresh:
                raise ValueError('Odometry stale')

            locked = self.update_lock(base)

        except (TransformException, ValueError):

            if self.mode in ('search', 'park'):
                # TF가 유효하지 않은 구간은 정지 관측시간에서 제외
                if self.mode == 'search':
                    self.search_dwell_until = None
                self.stop()

            return

        if self.mode in ('idle', 'motion'):
            return

        if locked is None:

            if self.mode == 'park':
                self.finish(False, 'Marker lock expired')

            elif now >= self.search_end:
                self.search_sweep_tick(base, now)

            else:
                self.stop()

            return

        if self.mode == 'search':

            swept = self.search_origin_yaw is not None
            self.search_turn_unresolved = False
            self.mode = 'park'
            self.parking_end = now + self.PARKING_TIMEOUT

            if swept:
                self.stop()
                return

        p, n = locked
        b, rot = self.unpack(base)

        # 마커 정면 24cm 지점
        parking_distance = (self.VIRTUAL_PARKING_DISTANCE
                            if self.target == 200 else self.PARKING_DISTANCE)
        goal = p[:2] + parking_distance * n
        pre_active = False
        if self._s1_park:
            if not self._s1_pre_decided:
                self._s1_pre_decided = True
                self._s1_pre = self.s1_pre_candidate(p, n, b, rot, self.parking_end-now)
                self.get_logger().info('S1 parking: ' + ('one-shot pre-alignment' if self._s1_pre is not None else 'direct normal goal'))
            if self._s1_pre is not None:
                pre = self._s1_pre
                rel_pre = rot.inv().apply([pre[0]-b[0], pre[1]-b[1], 0.0])
                # No reverse, no repeated pre-goal generation, no extra alignment stop.
                final_eta = np.linalg.norm(goal-b[:2]) / 0.06 + 2.0
                if (math.hypot(rel_pre[0], rel_pre[1]) <= 0.035
                        or rel_pre[0] <= 0.0 or self.parking_end-now < final_eta):
                    self._s1_pre = None
                    self.get_logger().info('S1 parking: continue direct normal goal')
                else:
                    goal = pre
                    pre_active = True

        if self._s1_park and not pre_active:
            self.s1_final_visual_parking(p, b, rot, now)
            return

        rel = rot.inv().apply([
            goal[0] - b[0],
            goal[1] - b[1],
            0.0
        ])

        normal = rot.inv().apply([
            -n[0], -n[1], 0.0
        ])

        distance = float(
            np.linalg.norm(rel[:2])
        )

        yaw_error = math.atan2(
            normal[1], normal[0]
        )

        if not pre_active and distance <= self.POSITION_TOLERANCE:

            if abs(yaw_error) <= self.ANGLE_TOLERANCE:
                self.finish(True, 'Parking completed')
                return

            v = 0.0

            w = np.clip(
                yaw_error,
                -self.ANGULAR_SPEED,
                self.ANGULAR_SPEED
            )

        else:

            heading = math.atan2(rel[1], rel[0])

            # 목표점이 뒤쪽이면 재주차하지 않는다.
            if abs(heading) > math.pi / 2:
                self.finish(False, 'Parking goal behind')
                return

            w = np.clip(
                0.6 * heading,
                -self.ANGULAR_SPEED,
                self.ANGULAR_SPEED
            )

            v = min(
                self.LINEAR_SPEED,
                max(0.04, 0.8 * distance)
            )

            v *= max(0.0, math.cos(heading))

            if abs(heading) > 0.5:
                v = 0.0

        if not self.safe_publish(v, w):
            self.finish(False, 'Parking blocked')


def main(args=None):

    rclpy.init(args=args)
    node = ArUcoParking()

    try:
        rclpy.spin(node)

    except KeyboardInterrupt:
        pass

    finally:
        if rclpy.ok():
            node.stop()

        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
