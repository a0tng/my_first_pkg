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
        
        self.bridge = CvBridge()
        self.br = TransformBroadcaster(self)

        self.target_marker_id = None
        self.target_marker_sub = self.create_subscription(
            Int32,
            '/target_marker_id',
            self.target_marker_callback,
            10
        )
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

    def target_marker_callback(self, msg: Int32):
        self.target_marker_id = msg.data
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

        self.tracking_markers(cv_gray, img_msg.header.stamp)

    def tracking_markers(self, cv_gray, stamp):
        corners, marker_ids, _ = cv2.aruco.detectMarkers(
            cv_gray, self.marker_dict, parameters=self.ar_param
        )
        if marker_ids is None:
            visible_msg = Int32MultiArray()
            visible_msg.data = []
            self.visible_markers_pub.publish(visible_msg)
            return

        visible_ids = [int(mid) for mid in marker_ids.flatten()]
        visible_msg = Int32MultiArray()
        visible_msg.data = visible_ids
        self.visible_markers_pub.publish(visible_msg)

        rvecs, tvecs, _ = cv2.aruco.estimatePoseSingleMarkers(
            corners, self.marker_size, self.intrinsic_mat, self.distortion
        )
        R_corr = Rotation.from_euler('xyz', [-np.pi/2, 0, -np.pi/2]).as_matrix()

        for i, marker_id in enumerate(marker_ids.flatten()):
            tvec = tvecs[i][0]
            rvec = rvecs[i][0]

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


def main():
    rclpy.init()
    node = ArUcoTracker()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
