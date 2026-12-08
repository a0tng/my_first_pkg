
import math
import time

import numpy as np
import rclpy

from rclpy.node import Node
from rclpy.time import Time
from rclpy.qos import qos_profile_sensor_data

from geometry_msgs.msg import Twist, TransformStamped
from sensor_msgs.msg import LaserScan
from std_msgs.msg import Int32, Bool
from std_srvs.srv import SetBool, Trigger

from scipy.spatial.transform import Rotation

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

    FORWARD_SPEED = 0.08  # maximum; slow near the 5 cm target
    FORWARD_TIME = 2.0
    FORWARD_DISTANCE = 0.05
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

        self.create_timer(0.1, self.tick)

        self.get_logger().info('Parking controller ready')

    # ---------------- TF ----------------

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

    def scan_callback(self, msg):

        if (
            msg.header.frame_id.lstrip('/') != 'base_scan'
            or not self.fresh(msg.header.stamp)
        ):
            self.scan = None
            return

        ranges = np.asarray(msg.ranges)

        angles = (
            msg.angle_min
            + np.arange(len(ranges)) * msg.angle_increment
        )

        valid = (
            np.isfinite(ranges)
            & (ranges >= msg.range_min)
            & (ranges <= msg.range_max)
        )

        if not np.any(valid | np.isposinf(ranges)):
            self.scan = None
            return

        # URDF: LiDAR는 base_link보다 24mm 뒤에 위치
        x = ranges[valid] * np.cos(angles[valid]) - 0.024
        y = ranges[valid] * np.sin(angles[valid])

        self.scan = (x, y)
        self.scan_min = msg.range_min
        self.scan_stamp = msg.header.stamp
        self.scan_received = time.monotonic()

    # ---------------- 속도 제어 ----------------

    def stop(self):

        self.vel.publish(Twist())

    def safe_publish(self, v, w):

        if (
            self.scan is None
            or self.scan_stamp is None
            or time.monotonic() - self.scan_received > 0.7
            or not self.fresh(self.scan_stamp)
        ):
            self.stop()
            self.get_logger().warn(
                'LiDAR unavailable',
                throttle_duration_sec=1.0
            )
            return False
        
        x, y = self.scan

        # Parking에서 검출된 장애물을
        # 현재 LiDAR 데이터로 다시 확인
        is_forward = self.mode == 'motion' and v > 0.0

        if v > 0.0 and self.front_blocked:

            if self.blocked_points is None or len(x) == 0:
                self.stop()
                self.get_logger().warn('Previous obstacle not observable')
                return False

            points = np.column_stack((x, y))

            delta = (
                self.blocked_points[:, None, :]
                - points[None, :, :]
            )

            distances = np.linalg.norm(delta, axis=2)
            nearest = np.argmin(distances, axis=1)

            # 이전 장애물이 근거리 사각지대로
            # 사라졌다면 안전을 위해 정지
            if np.any(
                np.min(distances, axis=1) > 0.03
            ):
                self.stop()
                self.get_logger().warn('Previous obstacle match lost')
                return False

            self.blocked_points = points[nearest].copy()

            self.blocked_scan_ns = Time.from_msg(
                self.scan_stamp
            ).nanoseconds

        front = self.FORWARD_FRONT_MIN if is_forward else 0.12
        rear = 0.217
        side = 0.173
        margin = self.FORWARD_LIDAR_MARGIN if is_forward else 0.03
        horizon = self.FORWARD_PREDICTION_TIME if is_forward else 0.4

        # LiDAR 최소 측정거리 및 기존 안전여유 유지
        if v > 0.0 or abs(w) > 0.001:
            front = max(
                front,
                max(self.scan_min, 0.16) - 0.024 + margin
            )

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
                    self.front_blocked = True

                    self.blocked_points = np.column_stack(
                        (x[blocked], y[blocked])
                    )

                    self.blocked_scan_ns = Time.from_msg(
                        self.scan_stamp
                    ).nanoseconds
                    
                self.stop()

                self.get_logger().warn(
                    (f'Forward collision: front={front:.3f}m, '
                     f'limit={front + v * horizon:.3f}m, '
                     f'horizon={horizon:.2f}s'
                     if is_forward else 'Collision detected'),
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

    def select(self, msg):

        if msg.data == -1:

            if self.mode != 'idle':
                self.finish(False, 'cancelled')
            else:
                self.stop()

            self.target = None
            self.locked = None
            self.lock_samples.clear()
            self.lock_sample_stamp = -1
            return

        if self.mode != 'idle':
            return

        self.target = msg.data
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

            self.motion_speed = self.FORWARD_SPEED
            self.motion_duration = self.FORWARD_TIME

        else:

            self.motion_speed = self.BACKUP_SPEED
            self.motion_duration = self.BACKUP_TIME

        self.motion_end = None
        self.motion_last = None
        self.motion_origin = None
        self.motion_requested_at = time.monotonic()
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
                self.fresh(raw.header.stamp)
                and stamp >= self.selected_stamp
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
        axis = rot.apply([1.0, 0.0, 0.0])[:2]
        length = np.linalg.norm(axis)
        if not np.all(np.isfinite(p)) or not np.isfinite(length) or length < 0.2:
            raise ValueError('Forward odometry invalid')
        if self.motion_origin is None:
            self.motion_origin = (p[:2].copy(), axis / length)
        origin, direction = self.motion_origin
        return float(np.dot(p[:2] - origin, direction))

    # ---------------- 메인 제어 루프 ----------------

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

        # Forward / Backup
        if self.mode == 'motion':
            
            # Parking에서 충돌 판정이 발생했다면
            # Forward 시작 전 새로운 스캔을 한 번 확인
            if (
                self.motion_speed > 0.0
                and self.motion_end is None
                and self.front_blocked
            ):

                scan_ns = (
                    Time.from_msg(
                        self.scan_stamp
                    ).nanoseconds
                    if self.scan_stamp is not None
                    else 0
                )

                if scan_ns <= self.blocked_scan_ns:

                    self.stop()

                    if now - self.motion_requested_at > 0.7:
                        self.finish(
                            False,
                            'Fresh LiDAR unavailable'
                        )

                    return

            # Real and virtual Forward use measured displacement, max 2 s.
            progress = None
            if self.motion_speed > 0.0:
                try:
                    progress = self.forward_progress()
                except (TransformException, ValueError):
                    self.finish(False, 'Forward odometry unavailable')
                    return

                if progress >= self.FORWARD_DISTANCE:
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
                        self.FORWARD_DISTANCE - self.FORWARD_DISTANCE_TOL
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
                remaining = max(0.0, self.FORWARD_DISTANCE - progress)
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

            base = self.tf.lookup_transform(
                'odom', 'base_link', Time()
            )

            age_limit = (0.5 if self.mode == 'search' and
                         self.search_origin_yaw is not None else 1.0)
            if not self.fresh(base.header.stamp, age_limit):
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

        if distance <= self.POSITION_TOLERANCE:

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
