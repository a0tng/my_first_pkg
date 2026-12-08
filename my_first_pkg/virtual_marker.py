#!/usr/bin/env python3
"""ROS2 Humble: YOLO/SAM2 pixel + 2D LiDAR plane -> virtual ArUco.
Preview by default; shared MoveIt output requires explicit calibration/selection.
"""
import json
import math
from collections import deque

import cv2
import numpy as np
from scipy.spatial.transform import Rotation
import rclpy
from rclpy.node import Node
from rclpy.time import Time
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, LaserScan
from geometry_msgs.msg import TransformStamped, PointStamped
from std_msgs.msg import String, Int32
from tf2_ros import Buffer, TransformListener, TransformBroadcaster, TransformException


class VirtualMarker(Node):
    def __init__(self):
        super().__init__('virtual_marker')
        defaults = {
            'camera_info_topic': '/pi_camera/camera_info',
            'camera_frame': 'camera_rgb_frame',
            'fixed_frame': 'odom',
            'grasp_frame': 'base_footprint',
            'marker_id': 200,
            'test_mode': True,
            'offset_calibrated': False,
            'plane_offset': 0.0,
            'max_age': 1.0,
            'lock_timeout': 20.0,
            'max_sync_error': 0.12,
            'sector_deg': 20.0,
            'max_range': 3.0,
            'ransac_threshold': 0.015,
            'min_inliers': 8,
            'min_span': 0.12,
            'max_extrapolation': 0.05,
            'moveit_x_offset': 0.02,
            'moveit_z_offset': 0.15,
        }
        for key, value in defaults.items():
            self.declare_parameter(key, value)
        self.info = None
        self.scans = deque(maxlen=40)
        self.selected_id = None
        self.selected_at = None
        self.locked_target = None
        self.selected_at = None
        self.rng = np.random.default_rng(42)
        self.tf = Buffer()
        self.listener = TransformListener(self.tf, self)
        self.br = TransformBroadcaster(self)
        self.create_subscription(CameraInfo, self.p('camera_info_topic'),
                                 self.on_info, qos_profile_sensor_data)
        self.create_subscription(LaserScan, '/scan', self.on_scan,
                                 qos_profile_sensor_data)
        self.create_subscription(String, '/yolo_sam/detection', self.on_detection, 1)
        self.create_subscription(Int32, '/target_marker_id', self.on_target, 10)
        self.create_subscription(Int32, '/virtual_marker/select', self.on_select, 10)
        self.preview_pub = self.create_publisher(PointStamped, '/virtual_marker/point', 1)
        self.target_pub = self.create_publisher(PointStamped, '/aruco/target_position', 10)
        self.status_pub = self.create_publisher(String, '/virtual_marker/status', 1)
        self.last_warning = None
        self.lock_timer = self.create_timer(0.1, self.publish_locked)
        self.get_logger().info('Virtual marker ready; preview mode by default')

    def p(self, name):
        return self.get_parameter(name).value

    def on_info(self, msg):
        self.info = msg

    def on_scan(self, msg):
        self.scans.append(msg)

    def on_select(self, msg):
        self.selected_id = msg.data    
        self.selected_at = self.get_clock().now()
        self.locked_target = None

    def on_target(self, msg):
        if msg.data != self.p('marker_id'):
            self.on_select(msg)

    def status(self, valid, reason, **extra):
        self.status_pub.publish(String(data=json.dumps({
            'valid': valid, 'reason': reason, **extra
        })))
        if not valid and reason != self.last_warning:
            self.get_logger().warn(reason)
        self.last_warning = None if valid else reason

    def lookup(self, target, source, stamp):
        # Use the actual acquisition time, not latest TF.
        trans = self.tf.lookup_transform(target, source, stamp).transform
        q = trans.rotation
        t = trans.translation
        R = Rotation.from_quat([q.x, q.y, q.z, q.w]).as_matrix()
        return R, np.array([t.x, t.y, t.z])

    def camera_ray(self, u, v, stamp):
        K = np.array(self.info.k, dtype=float).reshape(3, 3)
        if K[0, 0] <= 0 or K[1, 1] <= 0:
            raise ValueError('CameraInfo is uncalibrated')
        uv = np.array([[[u, v]]], dtype=np.float64)
        D = np.array(self.info.d, dtype=float)
        if self.info.distortion_model == 'equidistant':
            xy = cv2.fisheye.undistortPoints(uv, K, D)[0, 0]
        elif self.info.distortion_model in ('', 'plumb_bob', 'rational_polynomial'):
            xy = cv2.undistortPoints(uv, K, D if D.size else None)[0, 0]
        else:
            raise ValueError('Unsupported camera distortion model')
        # Same optical -> camera_rgb_frame convention as aruco_tracker.py.
        ray = np.array([1.0, -xy[0], -xy[1]])
        R, O = self.lookup(self.p('fixed_frame'), self.p('camera_frame'), stamp)
        ray = R @ ray
        return O, ray / np.linalg.norm(ray)

    def scan_points(self, scan):
        r = np.asarray(scan.ranges, dtype=float)
        a = scan.angle_min + np.arange(r.size) * scan.angle_increment
        valid = np.isfinite(r) & (r >= scan.range_min) & (r <= scan.range_max)
        valid &= r <= self.p('max_range')
        r, a = r[valid], a[valid]
        pts = np.column_stack((r * np.cos(a), r * np.sin(a), np.zeros(r.size)))
        R, T = self.lookup(self.p('fixed_frame'), scan.header.frame_id,
                           Time.from_msg(scan.header.stamp))
        return (pts @ R.T + T)[:, :2]

    def fit_plane(self, points, O, ray):
        # RANSAC in horizontal XY, restricting to the object's viewing sector.
        d = ray[:2]
        if np.linalg.norm(d) < 1e-6:
            raise ValueError('Camera ray is nearly vertical')
        d = d / np.linalg.norm(d)
        v = points - O[:2]
        norm = np.linalg.norm(v, axis=1)
        cos_angle = (v @ d) / np.maximum(norm, 1e-9)
        points = points[(norm > 0.05) &
                        (cos_angle >= math.cos(math.radians(self.p('sector_deg'))))]
        minimum = self.p('min_inliers')
        threshold = self.p('ransac_threshold')
        if len(points) < minimum:
            raise ValueError('Not enough LiDAR points in target sector')
        best = None
        for _ in range(100):
            p, q = points[self.rng.choice(len(points), 2, replace=False)]
            delta = q - p
            length = np.linalg.norm(delta)
            if length < 0.05:
                continue
            n = np.array([-delta[1], delta[0]]) / length
            if n @ (O[:2] - p) < 0:
                n = -n
            if n @ d > -0.35:
                continue
            c = -n @ p
            inliers = points[np.abs(points @ n + c) <= threshold]
            if len(inliers) < minimum:
                continue
            tangent = np.array([-n[1], n[0]])
            along = (inliers - p) @ tangent
            if np.ptp(along) < self.p('min_span'):
                continue
            hit = O[:2] - (n @ O[:2] + c) / (n @ d) * d
            s = (hit - p) @ tangent
            extra = self.p('max_extrapolation')
            if not (along.min() - extra <= s <= along.max() + extra):
                continue
            if best is None or len(inliers) > len(best):
                best = inliers
        if best is None:
            raise ValueError('No suitable LiDAR plane')
        # Refine the best plane using SVD / total least squares.
        center = best.mean(axis=0)
        _, _, vt = np.linalg.svd(best - center, full_matrices=False)
        n = vt[-1]
        if n @ (O[:2] - center) < 0:
            n = -n
        c = -n @ center
        if n @ d > -0.35:
            raise ValueError('Plane and ray are nearly parallel')
        tangent = np.array([-n[1], n[0]])
        span = (best - center) @ tangent
        hit = O[:2] - (n @ O[:2] + c) / (n @ d) * d
        s = (hit - center) @ tangent
        extra = self.p('max_extrapolation')
        if not span.min() - extra <= s <= span.max() + extra:
            raise ValueError('Plane intersection outside observed segment')
        # Positive offset moves the plane toward the camera (negative is allowed).
        return n, c - self.p('plane_offset'), len(best)

    def on_detection(self, msg):
        test = self.p('test_mode')
        if not test:
            if self.selected_id != self.p('marker_id'):
                return
            
        try:
            if not test and not self.p('offset_calibrated'):
                raise ValueError('Calibrate plane_offset before enabling shared output')
            data = json.loads(msg.data)
            if not data.get('valid'):
                raise ValueError('No valid YOLO/SAM2 target')
            if self.info is None or not self.scans:
                raise ValueError('Waiting for CameraInfo and LaserScan')
            s = data['stamp']
            stamp = Time(seconds=int(s['sec']), nanoseconds=int(s['nanosec']),
                         clock_type=self.get_clock().clock_type)
            if stamp.nanoseconds == 0:
                raise ValueError('Image timestamp is zero')
            age = (self.get_clock().now() - stamp).nanoseconds * 1e-9
            if not 0.0 <= age <= self.p('max_age'):
                raise ValueError('Image too old or clock mismatch')
            if not test and stamp < self.selected_at:
                raise ValueError('Image predates marker selection')
            if not test and self.locked_target is not None:
                if stamp.nanoseconds <= self.locked_target[2]:
                    return
            if (data['width'], data['height']) != (self.info.width, self.info.height):
                raise ValueError('CameraInfo and image resolution mismatch')
            u, v = float(data['u']), float(data['v'])
            if not (0 <= u < data['width'] and 0 <= v < data['height']):
                raise ValueError('Invalid mask centroid')
            scan = min(self.scans, key=lambda m: abs(
                m.header.stamp.sec * 10**9 + m.header.stamp.nanosec - stamp.nanoseconds))
            dt = abs(scan.header.stamp.sec * 10**9 + scan.header.stamp.nanosec -
                     stamp.nanoseconds) * 1e-9
            if dt > self.p('max_sync_error'):
                raise ValueError('Image/LiDAR timestamps too far apart')
            O, ray = self.camera_ray(u, v, stamp)
            points = self.scan_points(scan)
            n, c, count = self.fit_plane(points, O, ray)
            den = n @ ray[:2]
            if abs(den) < 0.1:
                raise ValueError('Ray/plane denominator too small')
            distance = -(n @ O[:2] + c) / den
            if not 0.05 <= distance <= self.p('max_range'):
                raise ValueError('Invalid ray/plane intersection distance')
            P = O + distance * ray
            if not np.all(np.isfinite(P)):
                raise ValueError('Nonfinite target position')
            if test:
                self.publish_result(P, n, stamp, True)
                self.status(True, 'preview', xyz=P.tolist(), stamp_ns=stamp.nanoseconds)
            else:
                first_sample = self.locked_target is None
                self.locked_target = (P.copy(), n.copy(), stamp.nanoseconds)
                if first_sample:
                    self.get_logger().info(f'Virtual Marker acquired: {P.tolist()}')
                self.publish_locked()
        except (ValueError, KeyError, TypeError, IndexError, TransformException,
                cv2.error, np.linalg.LinAlgError) as e:
            if not test and self.locked_target is not None:
                self.get_logger().warn(f'Vision update skipped; holding last target: {e}', throttle_duration_sec=2.0)
                return
            self.status(False, str(e))
    
    def publish_locked(self):

        if self.locked_target is None:
            return

        if self.selected_id != self.p('marker_id'):
            return

        P, n, acquired_ns = self.locked_target
        # Republished TF timestamps must not extend the lifetime of an old detection.
        acquisition_age = (self.get_clock().now().nanoseconds - acquired_ns) * 1e-9
        if not 0.0 <= acquisition_age <= self.p('lock_timeout'):
            self.status(False, 'Virtual Marker acquisition expired')
            return

        try:
            trans = self.tf.lookup_transform(
                self.p('grasp_frame'),
                self.p('fixed_frame'),
                Time()
            )

            stamp = Time.from_msg(
                trans.header.stamp
            )

            age = (
                self.get_clock().now().nanoseconds
                - stamp.nanoseconds
            ) * 1e-9

            if stamp.nanoseconds == 0 or not 0.0 <= age <= 1.0:
                self.status(False, 'Odometry TF not fresh')
                return

            ref = self.publish_result(
                P, n, stamp, False
            )

            self.status(
                True,
                'target',
                locked=True,
                xyz=P.tolist(),
                grasp_ref=ref.tolist(),
                calibrated=self.p('offset_calibrated'),
                marker_id=self.p('marker_id'),
                acquired_ns=acquired_ns,
                stamp_ns=stamp.nanoseconds
            )

        except (TransformException, ValueError) as e:
            self.status(False, str(e))
    
    def publish_result(self, P, n, stamp, test):
        # ArUco convention: +Z faces the observer, +Y points up.
        z = np.array([n[0], n[1], 0.0])
        y = np.array([0.0, 0.0, 1.0])
        x = np.cross(y, z)
        q = Rotation.from_matrix(np.column_stack((x, y, z))).as_quat()
        # MoveIt already adds X/Z offsets in base_footprint; compensate in that frame.
        R, T = self.lookup(self.p('grasp_frame'), self.p('fixed_frame'), stamp)
        grasp = R @ P + T
        ref = grasp - np.array([self.p('moveit_x_offset'), 0.0, self.p('moveit_z_offset')])
        tf = TransformStamped()
        tf.header.stamp = stamp.to_msg()
        tf.header.frame_id = self.p('fixed_frame')
        tf.child_frame_id = ('virtual_marker_preview' if test else f'ar_marker_{self.p("marker_id")}')
        tf.transform.translation.x, tf.transform.translation.y, tf.transform.translation.z = map(float, P)
        tf.transform.rotation.x, tf.transform.rotation.y, tf.transform.rotation.z, tf.transform.rotation.w = map(float, q)
        self.br.sendTransform(tf)
        preview = PointStamped()
        preview.header = tf.header
        preview.point.x, preview.point.y, preview.point.z = map(float, P)
        self.preview_pub.publish(preview)
        if not test:
            point = PointStamped()
            point.header.stamp = stamp.to_msg()
            point.header.frame_id = self.p('grasp_frame')
            point.point.x, point.point.y, point.point.z = map(float, ref)
            self.target_pub.publish(point)
        return ref


def main(args=None):
    rclpy.init(args=args)
    node = VirtualMarker()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()