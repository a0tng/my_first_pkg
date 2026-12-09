import time

import cv2
from cv_bridge import CvBridge
from geometry_msgs.msg import TransformStamped, PointStamped
from std_msgs.msg import Int32, Int32MultiArray
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import CameraInfo
from sensor_msgs.msg import CompressedImage
from tf2_ros import TransformBroadcaster


class ArUcoTracker(Node):

    def __init__(self):
        super().__init__('aruco_tracker')

        self.declare_parameter('marker_size', 0.025)
        self.declare_parameter('enabled', True)
        self.marker_size = self.get_parameter('marker_size').get_parameter_value().double_value
        self.get_logger().info(f'marker size: {self.marker_size}')

        self.sub_camera_info = self.create_subscription(
            CameraInfo,
            '/camera/camera_info',
            self.camera_info_callback,
            qos_profile_sensor_data
            )
        
        self.sub_camera_image = self.create_subscription(
            CompressedImage,
            '/camera/image_raw/compressed',
            self.image_callback,
            QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST)
            )


        self.marker_dict_id = 'DICT_4X4_50'

        self.camera_info_msg = None
        self.intrinsic_mat = None
        self.distortion = None

        dict_id = getattr(cv2.aruco, self.marker_dict_id)
        self.marker_dict = cv2.aruco.getPredefinedDictionary(dict_id)
        
        if hasattr(cv2.aruco, 'DetectorParameters_create'):
            self.ar_param = cv2.aruco.DetectorParameters_create()
        else:
            self.ar_param = cv2.aruco.DetectorParameters()

        self.ar_param.cornerRefinementMethod = (
            cv2.aruco.CORNER_REFINE_SUBPIX
        )
        
        # Small-marker contrast fallback, only every second missed frame.
        self.clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
        self.miss_count = 0
        half = self.marker_size / 2.0
        # IPPE_SQUARE requires this exact corner order.
        self.obj_points = np.array([
            [-half, half, 0.0], [half, half, 0.0],
            [half, -half, 0.0], [-half, -half, 0.0]
        ], dtype=np.float64)

        self.bridge = CvBridge()
        self.br = TransformBroadcaster(self)

        self.final_s1_tracking = False
        self.final_prev_normals = {}
        self.final_miss_count = 0
        self.final_obj_points = self.obj_points.astype(np.float32)
        self.final_R_corr = Rotation.from_euler(
            'xyz', [-np.pi / 2.0, 0.0, -np.pi / 2.0]).as_matrix()
        if hasattr(cv2.aruco, 'DetectorParameters_create'):
            self.final_ar_param = cv2.aruco.DetectorParameters_create()
        else:
            self.final_ar_param = cv2.aruco.DetectorParameters()
        # 소형(2.5cm) + 대각선 인식률과 통합 런치 CPU 부하 균형 튜닝
        self.final_ar_param.minMarkerPerimeterRate = 0.015
        self.final_ar_param.polygonalApproxAccuracyRate = 0.05
        self.final_ar_param.adaptiveThreshWinSizeMin = 3
        self.final_ar_param.adaptiveThreshWinSizeMax = 21
        self.final_ar_param.adaptiveThreshWinSizeStep = 6
        self.final_ar_param.adaptiveThreshConstant = 7
        self.final_ar_param.perspectiveRemovePixelPerCell = 8
        self.final_ar_param.perspectiveRemoveIgnoredMarginPerCell = 0.2
        self.final_ar_param.maxErroneousBitsInBorderRate = 0.45
        self.final_ar_param.errorCorrectionRate = 0.8
        self.final_ar_param.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        self.final_ar_param.cornerRefinementWinSize = 5
        self.final_ar_param.cornerRefinementMaxIterations = 30

        self.target_marker_id = None
        self.target_marker_sub = self.create_subscription(
            Int32,
            '/target_marker_id',
            self.target_marker_callback,
            10
        )
        self.create_subscription(Int32, '/scenario1/target_marker_id', self.target_marker_s1_callback, 10)
        self.visible_markers_pub = self.create_publisher(
            Int32MultiArray,
            '/aruco/visible_markers',
            10
        )
        self.target_position_pub = self.create_publisher(
            PointStamped,
            '/aruco/target_position',
            10
        )

    def target_marker_s1_callback(self, msg: Int32):
        self.target_marker_callback(msg)
        self.final_s1_tracking = msg.data >= 0 and msg.data != 200

    def target_marker_callback(self, msg: Int32):
        self.final_s1_tracking = False
        self.target_marker_id = msg.data
        self.miss_count = 0
        self.get_logger().info(f'Target marker ID selected: {self.target_marker_id}')

    
    def camera_info_callback(self, camera_info_msg):

        k = np.asarray(
            camera_info_msg.k,
            dtype=float
        ).reshape(3, 3)

        d = np.asarray(
            camera_info_msg.d,
            dtype=float
        )

        if (
            camera_info_msg.width <= 0
            or camera_info_msg.height <= 0
            or not np.all(np.isfinite(k))
            or not np.all(np.isfinite(d))
            or k[0, 0] <= 0.0
            or k[1, 1] <= 0.0
            or not np.isclose(k[2, 2], 1.0)
            or d.size not in (0, 4, 5, 8, 12, 14)
            or camera_info_msg.distortion_model
            not in ('', 'plumb_bob', 'rational_polynomial')
        ):
            self.camera_info_msg = None
            self.get_logger().warn(
                'Invalid camera calibration',
                throttle_duration_sec=2.0
            )
            return

        self.camera_info_msg = camera_info_msg
        self.intrinsic_mat = k
        self.distortion = d
    
    def image_callback(self, img_msg: CompressedImage):

        if not self.get_parameter('enabled').value:
            return

        if self.camera_info_msg is None:
            self.get_logger().warn(
                'No camera info',
                throttle_duration_sec=2.0
            )
            return

        np_arr = np.frombuffer(img_msg.data, dtype=np.uint8)
        cv_gray = cv2.imdecode(np_arr, cv2.IMREAD_GRAYSCALE)

        if cv_gray is None:
            return

        height, width = cv_gray.shape[:2]

        if (
            width != self.camera_info_msg.width
            or height != self.camera_info_msg.height
        ):
            self.get_logger().warn(
                f'CameraInfo mismatch: '
                f'image={width}x{height}, '
                f'info={self.camera_info_msg.width}x'
                f'{self.camera_info_msg.height}',
                throttle_duration_sec=2.0
            )
            return

        self.tracking_markers(
            cv_gray,
            img_msg.header.stamp
        )

    def estimate_pose_stable(self, corner):
        """Choose a finite, front-facing, positive-depth planar PnP solution.
        The parking node performs temporal normal filtering in odom, not camera.
        """
        img = np.asarray(corner, dtype=np.float64).reshape(4, 2)
        if not np.all(np.isfinite(img)):
            return None

        def candidate(rvec, tvec):
            r = np.asarray(rvec, dtype=float).reshape(3)
            t = np.asarray(tvec, dtype=float).reshape(3)
            if not np.all(np.isfinite(r)) or not np.all(np.isfinite(t)):
                return None
            rot, _ = cv2.Rodrigues(r)
            camera_points = (rot @ self.obj_points.T).T + t
            if np.any(camera_points[:, 2] <= 0.0) or np.dot(rot[:, 2], t) >= 0.0:
                return None
            projected, _ = cv2.projectPoints(self.obj_points, r, t,
                                             self.intrinsic_mat, self.distortion)
            error = float(np.sqrt(np.mean(np.sum(
                (projected.reshape(4, 2) - img) ** 2, axis=1))))
            if not np.isfinite(error):
                return None
            return error, r, t

        try:
            if hasattr(cv2, 'solvePnPGeneric') and hasattr(cv2, 'SOLVEPNP_IPPE_SQUARE'):
                result = cv2.solvePnPGeneric(
                    self.obj_points, img, self.intrinsic_mat, self.distortion,
                    flags=cv2.SOLVEPNP_IPPE_SQUARE)
                if result[0]:
                    options = [candidate(r, t) for r, t in zip(result[1], result[2])]
                    options = [c for c in options if c is not None]
                    if options:
                        _, r, t = min(options, key=lambda c: c[0])
                        return r, t
        except (cv2.error, ValueError):
            pass

        # Compatibility and degenerate IPPE cases: keep existing estimator.
        try:
            rvecs, tvecs, _ = cv2.aruco.estimatePoseSingleMarkers(
                [corner], self.marker_size, self.intrinsic_mat, self.distortion)
            result = candidate(rvecs[0][0], tvecs[0][0])
            if result is not None:
                return result[1], result[2]
        except (cv2.error, ValueError, IndexError, TypeError):
            pass
        return None

    def tracking_markers(self, cv_gray, stamp):
        if self.final_s1_tracking:
            return self.tracking_markers_final_s1(cv_gray, stamp)
        corners, marker_ids, _ = cv2.aruco.detectMarkers(
            cv_gray, self.marker_dict, parameters=self.ar_param
        )
        # Preserve original detections; add only previously missing IDs.
        ids = [] if marker_ids is None else [int(x) for x in marker_ids.flatten()]
        missing = not ids or (self.target_marker_id is not None and
                              self.target_marker_id >= 0 and self.target_marker_id not in ids)
        if missing:
            self.miss_count += 1
            if self.miss_count % 2 == 0:
                extra_corners, extra_ids, _ = cv2.aruco.detectMarkers(
                    self.clahe.apply(cv_gray), self.marker_dict, parameters=self.ar_param)
                if extra_ids is not None:
                    corners = list(corners) if corners is not None else []
                    for corner, mid in zip(extra_corners, extra_ids.flatten()):
                        mid = int(mid)
                        if mid not in ids:
                            corners.append(corner)
                            ids.append(mid)
                    if ids:
                        marker_ids = np.asarray(ids, dtype=np.int32).reshape(-1, 1)
        else:
            self.miss_count = 0

        if marker_ids is None:
            visible_msg = Int32MultiArray()
            visible_msg.data = []
            self.visible_markers_pub.publish(visible_msg)
            return

        visible_ids = [int(mid) for mid in marker_ids.flatten()]
        visible_msg = Int32MultiArray()
        visible_msg.data = visible_ids
        self.visible_markers_pub.publish(visible_msg)

        R_corr = Rotation.from_euler('xyz', [-np.pi/2, 0, -np.pi/2]).as_matrix()

        for i, marker_id in enumerate(marker_ids.flatten()):
            estimate = self.estimate_pose_stable(corners[i])
            if estimate is None:
                continue
            rvec, tvec = estimate

            R_marker, _ = cv2.Rodrigues(rvec)
            R_corrected = R_corr @ R_marker
            t_corrected = R_corr @ tvec
            quat = Rotation.from_matrix(R_corrected).as_quat()

            t_msg = TransformStamped()
            t_msg.header.stamp = stamp
            t_msg.header.frame_id = 'camera_rgb_frame'
            t_msg.child_frame_id = f'ar_marker_{marker_id}'
            t_msg.transform.translation.x = float(t_corrected[0])
            t_msg.transform.translation.y = float(t_corrected[1])
            t_msg.transform.translation.z = float(t_corrected[2])
            t_msg.transform.rotation.x = float(quat[0])
            t_msg.transform.rotation.y = float(quat[1])
            t_msg.transform.rotation.z = float(quat[2])
            t_msg.transform.rotation.w = float(quat[3])

            self.br.sendTransform(t_msg)

            if self.target_marker_id == int(marker_id):
                point_msg = PointStamped()
                point_msg.header.stamp = stamp
                point_msg.header.frame_id = 'camera_rgb_frame'
                point_msg.point.x = float(t_corrected[0])
                point_msg.point.y = float(t_corrected[1])
                point_msg.point.z = float(t_corrected[2])
                self.target_position_pub.publish(point_msg)


    def estimate_pose_final_s1(self, corner, marker_id: int):
        """IPPE_SQUARE로 두 평면 해를 비교해 대각선 yaw 반전을 억제한다."""
        img_pts = corner.reshape(4, 2).astype(np.float32)

        if hasattr(cv2, 'solvePnPGeneric') and hasattr(cv2, 'SOLVEPNP_IPPE_SQUARE'):
            retval, rvecs, tvecs, reproj_errs = cv2.solvePnPGeneric(
                self.final_obj_points,
                img_pts,
                self.intrinsic_mat,
                self.distortion,
                flags=cv2.SOLVEPNP_IPPE_SQUARE,
            )
            if retval > 0 and len(rvecs) > 0:
                now = time.monotonic()
                prev = self.final_prev_normals.get(marker_id)
                prev_normal = prev[0] if (prev is not None and now - prev[1] < 0.6) else None

                candidates = []
                for idx in range(len(rvecs)):
                    rvec = rvecs[idx].reshape(3)
                    tvec = tvecs[idx].reshape(3)
                    err = float(reproj_errs[idx][0]) if reproj_errs is not None else 0.0
                    if tvec[2] <= 0.0:
                        continue
                    R_m, _ = cv2.Rodrigues(rvec)
                    normal_opt = R_m[:, 2]
                    if normal_opt[2] >= 0.0:
                        continue
                    candidates.append((rvec, tvec, R_m, normal_opt, err))

                if candidates:
                    if len(candidates) == 1:
                        best = candidates[0]
                    else:
                        c0, c1 = candidates[0], candidates[1]
                        if (
                            prev_normal is not None
                            and c1[4] <= c0[4] * 1.5
                            and float(np.dot(c1[3], prev_normal))
                            > float(np.dot(c0[3], prev_normal)) + 0.15
                        ):
                            best = c1
                        else:
                            best = c0

                    self.final_prev_normals[marker_id] = (best[3], now)
                    return best[0], best[1]

        rvecs, tvecs, _ = cv2.aruco.estimatePoseSingleMarkers(
            [corner], self.marker_size, self.intrinsic_mat, self.distortion
        )
        return rvecs[0][0], tvecs[0][0]

    def tracking_markers_final_s1(self, cv_gray, stamp):
        # Final detection and candidate selection; retain existing ROS outputs.
        corners, marker_ids, _ = cv2.aruco.detectMarkers(
            cv_gray, self.marker_dict, parameters=self.final_ar_param)
        if marker_ids is None:
            self.final_miss_count += 1
            if self.final_miss_count % 2 == 0:
                corners, marker_ids, _ = cv2.aruco.detectMarkers(
                    self.clahe.apply(cv_gray), self.marker_dict,
                    parameters=self.final_ar_param)
        else:
            self.final_miss_count = 0
        ids = [] if marker_ids is None else [int(mid) for mid in marker_ids.flatten()]
        self.visible_markers_pub.publish(Int32MultiArray(data=ids))
        if marker_ids is None:
            return
        R_corr = self.final_R_corr
        for i, marker_id in enumerate(ids):
            try:
                rvec, tvec = self.estimate_pose_final_s1(corners[i], marker_id)
                if not (np.all(np.isfinite(rvec)) and np.all(np.isfinite(tvec))) or tvec[2] <= 0:
                    continue
                R_marker, _ = cv2.Rodrigues(rvec)
                t = R_corr @ tvec
                quat = Rotation.from_matrix(R_corr @ R_marker).as_quat()
            except (cv2.error, ValueError, IndexError, TypeError):
                continue
            msg = TransformStamped()
            msg.header.stamp = stamp
            msg.header.frame_id = 'camera_rgb_frame'
            msg.child_frame_id = f'ar_marker_{marker_id}'
            msg.transform.translation.x, msg.transform.translation.y, msg.transform.translation.z = map(float, t)
            msg.transform.rotation.x, msg.transform.rotation.y, msg.transform.rotation.z, msg.transform.rotation.w = map(float, quat)
            self.br.sendTransform(msg)
            if self.target_marker_id == marker_id:
                point = PointStamped()
                point.header = msg.header
                point.point.x, point.point.y, point.point.z = map(float, t)
                self.target_position_pub.publish(point)


def main():
    rclpy.init()
    node = ArUcoTracker()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
