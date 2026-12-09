#!/usr/bin/env python3
#
# Copyright 2025 ROBOTIS CO., LTD.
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
#
# Author: ChanHyeong Lee (tuned for small 2.5 cm markers + low-latency integrated launch)

import time

import cv2
from cv_bridge import CvBridge
from geometry_msgs.msg import TransformStamped
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import (
    HistoryPolicy,
    QoSProfile,
    ReliabilityPolicy,
    qos_profile_sensor_data,
)
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import CameraInfo
from sensor_msgs.msg import CompressedImage
from tf2_ros import TransformBroadcaster


class ArUcoTracker(Node):

    def __init__(self):
        super().__init__('aruco_tracker')

        self.declare_parameter('launch_mode', 'actual')
        launch_mode = self.get_parameter('launch_mode').value
        self.get_logger().info(f'Launch mode is: {launch_mode}')

        self.declare_parameter('enabled', True)
        self.declare_parameter('marker_size', 0.025)
        self.marker_size = (
            self.get_parameter('marker_size').get_parameter_value().double_value
        )
        self.get_logger().info(f'marker size: {self.marker_size}')

        if launch_mode == 'simulation':
            camera_info_topic = '/pi_camera/camera_info'
            camera_image_topic = '/pi_camera/image_raw/compressed'
        else:
            camera_info_topic = '/camera/camera_info'
            camera_image_topic = '/camera/image_raw/compressed'

        # 통합 런치 CPU 부하 시 영상 큐 밀림 방지를 위해 depth=1 BEST_EFFORT 사용
        image_qos = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
        )

        self.sub_camera_info = self.create_subscription(
            CameraInfo,
            camera_info_topic,
            self.camera_info_callback,
            qos_profile_sensor_data,
        )
        self.sub_camera_image = self.create_subscription(
            CompressedImage,
            camera_image_topic,
            self.image_callback,
            image_qos,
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

        # 소형(2.5cm) + 대각선 인식률과 통합 런치 CPU 부하 균형 튜닝
        self.ar_param.minMarkerPerimeterRate = 0.015
        self.ar_param.polygonalApproxAccuracyRate = 0.05
        self.ar_param.adaptiveThreshWinSizeMin = 3
        self.ar_param.adaptiveThreshWinSizeMax = 21
        self.ar_param.adaptiveThreshWinSizeStep = 6
        self.ar_param.adaptiveThreshConstant = 7
        self.ar_param.perspectiveRemovePixelPerCell = 8
        self.ar_param.perspectiveRemoveIgnoredMarginPerCell = 0.2
        self.ar_param.maxErroneousBitsInBorderRate = 0.45
        self.ar_param.errorCorrectionRate = 0.8
        self.ar_param.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        self.ar_param.cornerRefinementWinSize = 5
        self.ar_param.cornerRefinementMaxIterations = 30

        self.clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
        self.miss_count = 0

        half = self.marker_size / 2.0
        self.obj_points = np.array(
            [
                [-half, half, 0.0],
                [half, half, 0.0],
                [half, -half, 0.0],
                [-half, -half, 0.0],
            ],
            dtype=np.float32,
        )

        # OpenCV optical frame -> camera_rgb_frame 변환 행렬
        self.R_corr = Rotation.from_euler(
            'xyz', [-np.pi / 2.0, 0.0, -np.pi / 2.0]
        ).as_matrix()

        # 마커별 직전 법선 벡터 기록 (대각선 PnP 부호 반전 방지용)
        self.prev_normals = {}

        self.bridge = CvBridge()
        self.br = TransformBroadcaster(self)

    def camera_info_callback(self, camera_info_msg):
        self.camera_info_msg = camera_info_msg
        self.intrinsic_mat = np.reshape(np.array(self.camera_info_msg.k), (3, 3))
        self.distortion = np.array(self.camera_info_msg.d)
        self.destroy_subscription(self.sub_camera_info)

    def image_callback(self, img_msg: CompressedImage):
        if not self.get_parameter('enabled').value:
            return

        if self.camera_info_msg is None:
            self.get_logger().warn('No camera info', throttle_duration_sec=2.0)
            return

        np_arr = np.frombuffer(img_msg.data, dtype=np.uint8)
        cv_gray = cv2.imdecode(np_arr, cv2.IMREAD_GRAYSCALE)
        if cv_gray is None:
            return

        self.tracking_markers(cv_gray, img_msg.header.stamp)

    def estimate_pose_stable(self, corner, marker_id: int):
        """IPPE_SQUARE로 두 평면 해를 비교해 대각선 yaw 반전을 억제한다."""
        img_pts = corner.reshape(4, 2).astype(np.float32)

        if hasattr(cv2, 'solvePnPGeneric') and hasattr(cv2, 'SOLVEPNP_IPPE_SQUARE'):
            retval, rvecs, tvecs, reproj_errs = cv2.solvePnPGeneric(
                self.obj_points,
                img_pts,
                self.intrinsic_mat,
                self.distortion,
                flags=cv2.SOLVEPNP_IPPE_SQUARE,
            )
            if retval > 0 and len(rvecs) > 0:
                now = time.monotonic()
                prev = self.prev_normals.get(marker_id)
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

                    self.prev_normals[marker_id] = (best[3], now)
                    return best[0], best[1]

        rvecs, tvecs, _ = cv2.aruco.estimatePoseSingleMarkers(
            [corner], self.marker_size, self.intrinsic_mat, self.distortion
        )
        return rvecs[0][0], tvecs[0][0]

    def tracking_markers(self, cv_gray, stamp):
        corners, marker_ids, _ = cv2.aruco.detectMarkers(
            cv_gray, self.marker_dict, parameters=self.ar_param
        )

        # 원본 미검출 시 2프레임마다 CLAHE 대비 강조 재시도 (CPU 부하 절감)
        if marker_ids is None:
            self.miss_count += 1
            if self.miss_count % 2 == 0:
                enhanced = self.clahe.apply(cv_gray)
                corners, marker_ids, _ = cv2.aruco.detectMarkers(
                    enhanced, self.marker_dict, parameters=self.ar_param
                )
        else:
            self.miss_count = 0

        if marker_ids is None:
            return

        for i, marker_id in enumerate(marker_ids.flatten()):
            rvec, tvec = self.estimate_pose_stable(corners[i], int(marker_id))

            R_marker, _ = cv2.Rodrigues(rvec)
            R_corrected = self.R_corr @ R_marker
            t_corrected = self.R_corr @ tvec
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


def main():
    rclpy.init()
    node = ArUcoTracker()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()