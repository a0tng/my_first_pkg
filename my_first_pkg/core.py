#ros2 launch my_first_pkg core_node.launch.py
#ros2 run rqt_image_view rqt_image_view
#sudo timedatectl set-ntp true && sudo systemctl restart systemd-timesyncd

#ros2 launch turtlebot3_manipulation_bringup hardware.launch.py
#ros2 run camera_ros camera_node --ros-args \
#-p format:='RGB888' -p width:=320 -p height:=240 \
#-p camera_info_url:=file:///home/ung/.ros/camera_info/pi_camera_320x240.yaml
import threading
import time
import json
import math
import numpy as np
from rcl_interfaces.srv import GetParameters

from geometry_msgs.msg import PoseStamped
from nav2_msgs.action import NavigateToPose, BackUp, DriveOnHeading
from tf2_ros import Buffer, TransformListener, TransformException
from geometry_msgs.msg import Twist
from sensor_msgs.msg import LaserScan
from rclpy.qos import qos_profile_sensor_data
from scipy.spatial.transform import Rotation
from rclpy.time import Time
from action_msgs.msg import GoalStatus
import rclpy
from rclpy.action import ActionClient
from rclpy.node import Node
from std_msgs.msg import Bool
from std_msgs.msg import Int32
from std_msgs.msg import String
from std_srvs.srv import Trigger
from rcl_interfaces.srv import SetParameters
from rclpy.parameter import Parameter

class Core(Node):

    def __init__(self):
        super().__init__(
            'core',
            allow_undeclared_parameters=True,
            automatically_declare_parameters_from_overrides=True
        )

        self.initial_pose_client = self.create_client(
            Trigger,
            '/set_initial_pose'
        )
        
        self.target_class = 'bottle'
        self.yolo_param_client = self.create_client(
             SetParameters,
             '/yolo_sam_detect/set_parameters'
        )

        self.target_marker_pub = self.create_publisher(
            Int32,
            '/target_marker_id',
            10
        )
        self.manipulator_pub = self.create_publisher(
            String,
            '/manipulator_control',
            10
        )

        self.scenario_sub = self.create_subscription(
            String,
            '/scenario_selection',
            self.scenario_callback,
            10
        )
        self.is_parking_completed_sub = self.create_subscription(
            Bool,
            '/is_parking_completed',
            self.parking_callback,
            10
        )
        self.is_manipulator_completed_sub = self.create_subscription(
            Bool,
            '/is_manipulator_completed',
            self.manipulator_callback,
            10
        )

        self.virtual_status = {}
        self.virtual_select_pub = self.create_publisher(
            Int32,
            '/virtual_marker/select',
            10
        )

        self.virtual_status_sub = self.create_subscription(
            String,
            '/virtual_marker/status',
            self.virtual_status_callback,
            10
        )

        self.virtual_param_client = self.create_client(
            GetParameters,
            '/virtual_marker/get_parameters'
        )

        self.aruco_param_clint = self.create_client(SetParameters, '/aruco_tracker/set_parameters')

        self.active_detectors = set()
        self.perception_worker_active = False
        self.parking_in_progress = False
        self.selected_scenario = None
        self.scenario_running = False
        self.parking_event = threading.Event()
        self.manipulator_event = threading.Event()
        self.backup_client = ActionClient(self, BackUp, '/backup')
        self.forward_client = ActionClient(self, DriveOnHeading, '/drive_on_heading')
        self.forward_scan = None
        self.forward_scan_sub = self.create_subscription(LaserScan, '/scan', self.forward_scan_callback, qos_profile_sensor_data)
        self.cmd_vel_pub = self.create_publisher(Twist, '/cmd_vel', 10)
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        
    def scenario_callback(self, msg: String):

        if self.scenario_running or self.perception_worker_active:
            self.get_logger().info(
                'A scenario is already running.')
            return

        scenario, sep, target_class = msg.data.strip().partition(':')

        if scenario == 'room2':
            target_class = target_class if sep else 'bottle'

            if target_class not in ('bottle', 'cup'):
                self.get_logger().warn('Invalid target class')
                return

            self.target_class = target_class

        elif scenario != 'room1' or sep:
            self.get_logger().warn('Invalid scenario')
            return

        self.selected_scenario = scenario

        if self.selected_scenario == 'room1':
            target = self.run_scenario1

        elif self.selected_scenario == 'room2':
            target = self.run_scenario2

        else:
            self.get_logger().warn('Invalid scenario.')
            return

        self.scenario_running = True

        self.get_logger().info(
            f'Selected scenario: {self.selected_scenario}')

        self.perception_worker_active = True
        thread = threading.Thread(target=self.run_with_perception, args=(target,))
        thread.start()
        
    def set_initial_pose(self):

        if not self.initial_pose_client.wait_for_service(
            timeout_sec=10.0
        ):
            return False

        future = self.initial_pose_client.call_async(
            Trigger.Request()
        )

        deadline = time.monotonic() + 15.0

        while not future.done():
            if not rclpy.ok():
                return False

            if time.monotonic() >= deadline:
                return False

            time.sleep(0.1)

        try:
            return future.result().success

        except Exception:
            return False

    def parking_callback(self, msg: Bool):
        if msg.data:
            self.get_logger().info('Parking completed')
            self.parking_event.set()

    def manipulator_callback(self, msg: Bool):
        if msg.data:
            self.get_logger().info('Manipulator task completed.')
            self.manipulator_event.set()

    def list_to_pose_stamped(self, pose_list: list) -> PoseStamped:
        pose_msg = PoseStamped()
        pose_msg.header.stamp = self.get_clock().now().to_msg()
        pose_msg.header.frame_id = 'map'
        pose_msg.pose.position.x = pose_list[0]
        pose_msg.pose.position.y = pose_list[1]
        pose_msg.pose.position.z = pose_list[2]
        pose_msg.pose.orientation.x = pose_list[3]
        pose_msg.pose.orientation.y = pose_list[4]
        pose_msg.pose.orientation.z = pose_list[5]
        pose_msg.pose.orientation.w = pose_list[6]
        return pose_msg
    
    def virtual_status_callback(self, msg):
        try:
            data = json.loads(msg.data)
            self.virtual_status = (
                data if isinstance(data, dict) else {}
            )
        except (ValueError, TypeError):
            self.virtual_status = {}

    def wait_virtual_marker(self, marker_id, since, timeout=20.0, acquired_since=None):

        deadline = time.monotonic() + timeout

        while rclpy.ok() and time.monotonic() < deadline:

            data = self.virtual_status
            stamp = data.get('stamp_ns', 0)
            acquired = data.get('acquired_ns', 0)

            age = self.get_clock().now().nanoseconds - stamp

            if (
                data.get('valid') is True
                and data.get('locked') is True
                and data.get('calibrated') is True
                and data.get('marker_id') == marker_id
                and stamp >= since
                and (
                    acquired_since is None
                    or acquired >= acquired_since
                )
                and 0 <= age <= 1_000_000_000
            ):
                return data.copy()

            time.sleep(0.1)

        return None

    def set_detector(self, name, enabled):
        if not enabled and name not in self.active_detectors:
            return
        if name == 'aruco':
            client = self.aruco_param_clint
        elif name == 'yolo':
            client = self.yolo_param_client
        else:
            raise ValueError('Unknown detector')

        if enabled:
            self.active_detectors.add(name)
        if not client.wait_for_service(timeout_sec=5.0):
            raise RuntimeError(f'{name} service unavailable')
        req = SetParameters.Request()
        req.parameters = [Parameter('enabled', value=enabled).to_parameter_msg()]
        future = client.call_async(req)
        deadline = time.monotonic() + 5.0
        while not future.done():
            if not rclpy.ok() or time.monotonic() >= deadline:
                raise RuntimeError(f'{name} timeout')
            time.sleep(0.05)
        response = future.result()
        if(len(response.results) != 1 or not response.results[0].successful):
            raise RuntimeError(f'{name} parameter change failed')
        if not enabled:
            self.active_detectors.discard(name)
        self.get_logger().info(f'[PERCEPTION] {name}: {enabled}')

    def run_with_perception(self, target):
        try:
            target()
        except Exception as e:
            self.get_logger().error(str(e))
            self.scenario_running = True
        finally:
            try:
                if self.parking_in_progress:
                   self.target_marker_pub.publish(Int32(data=-1))
                   self.scenario_running = True
                   self.get_logger().error('Parking stop requested. Check robot.')
                else:
                    for name in tuple(self.active_detectors):
                        try:
                            self.set_detector(name, False)
                        except Exception as e:
                            self.get_logger().error(str(e))
                            self.scenario_running = True
            finally:
                self.perception_worker_active = False
    
    def safe_backup(self):

        def wait_future(future, timeout):
            deadline = time.monotonic() + timeout
            while not future.done():
                if not rclpy.ok() or time.monotonic() >= deadline:
                    raise RuntimeError('Backup timeout')
                time.sleep(0.1)
            return future.result()

        if not self.backup_client.wait_for_server(timeout_sec=5.0):
            raise RuntimeError('Backup server unavailable')

        goal = BackUp.Goal()
        goal.target.x = -0.1
        goal.speed = 0.05
        goal.time_allowance.sec = 10

        self.get_logger().info('Starting safe backup.')

        future = self.backup_client.send_goal_async(goal)

        try:
            handle = wait_future(future, 5.0)
        except RuntimeError:
            def cancel_late(f):
                h = f.result()
                if h and h.accepted:
                    h.cancel_goal_async()
            future.add_done_callback(cancel_late)
            raise

        if not handle.accepted:
            raise RuntimeError('Backup rejected')

        try:
            result = wait_future(handle.get_result_async(), 15.0)
        except RuntimeError:
            handle.cancel_goal_async()
            raise

        if result.status != GoalStatus.STATUS_SUCCEEDED:
            raise RuntimeError('Backup failed')

        self.get_logger().info('Safe backup completed.')
    
    def forward_scan_callback(self, msg):
        self.forward_scan = msg
        
    def safe_forward(self):

        distance = 0.03
        speed = 0.02
        timeout = 5.0

        def get_pose():
            tf = self.tf_buffer.lookup_transform(
                'odom', 'base_link', Time()
            )

            age = (
                self.get_clock().now().nanoseconds
                - Time.from_msg(tf.header.stamp).nanoseconds
            ) / 1e9

            if not 0.0 <= age <= 0.5:
                raise RuntimeError('Odometry expired')

            return tf.transform.translation

        try:
            start = get_pose()
            start_time = time.monotonic()

            self.get_logger().info('Starting safe forward.')

            while rclpy.ok():

                if time.monotonic() - start_time > timeout:
                    raise RuntimeError('Forward timeout')

                current = get_pose()

                moved = math.hypot(
                    current.x - start.x,
                    current.y - start.y
                )

                if moved >= distance:
                    break

                scan = self.forward_scan

                if scan is None:
                    raise RuntimeError('No LiDAR data')

                age = (
                    self.get_clock().now().nanoseconds
                    - Time.from_msg(scan.header.stamp).nanoseconds
                ) / 1e9

                if not 0.0 <= age <= 0.5:
                    raise RuntimeError('LiDAR data expired')

                ranges = np.array(scan.ranges)

                angles = (
                    scan.angle_min
                    + np.arange(len(ranges))
                    * scan.angle_increment
                )

                valid = (
                    np.isfinite(ranges)
                    & (ranges >= scan.range_min)
                    & (ranges <= scan.range_max)
                )

                if not np.any(valid):
                    raise RuntimeError('Invalid LiDAR data')

                tf = self.tf_buffer.lookup_transform(
                    'base_link',
                    scan.header.frame_id,
                    Time.from_msg(scan.header.stamp)
                )

                q = tf.transform.rotation
                p = tf.transform.translation

                points = np.column_stack((
                    ranges[valid] * np.cos(angles[valid]),
                    ranges[valid] * np.sin(angles[valid]),
                    np.zeros(np.count_nonzero(valid))
                ))

                points = Rotation.from_quat(
                    [q.x, q.y, q.z, q.w]
                ).apply(points)

                points += np.array([p.x, p.y, p.z])

                x = points[:, 0]
                y = points[:, 1]

                remaining = distance - moved

                # 기존 Parking 충돌 검사 영역
                collision = (
                    (x >= -0.217)
                    & (x <= 0.12 + remaining + 0.01)
                    & (np.abs(y) <= 0.173)
                )

                if np.any(collision):
                    raise RuntimeError('Forward obstacle detected')

                twist = Twist()
                twist.linear.x = speed

                self.cmd_vel_pub.publish(twist)
                time.sleep(0.1)

        finally:
            if rclpy.ok():
                self.cmd_vel_pub.publish(Twist())

        if not rclpy.ok():
            raise RuntimeError('Forward interrupted')

        self.get_logger().info('Safe forward completed.')

    def get_fresh_marker(self, marker_id, since):
        deadline = time.monotonic() + 5.0
        while rclpy.ok() and time.monotonic() < deadline:
            try: 
                trans = self.tf_buffer.lookup_transform('base_footprint', f'ar_marker_{marker_id}', Time())
                stamp = Time.from_msg(trans.header.stamp).nanoseconds
                age = (self.get_clock().now().nanoseconds - stamp) / 1e9
                if stamp >= since and 0.0 <= age <= 0.3:
                    return trans.transform.translation
            except TransformException:
                pass
            time.sleep(0.1)
        raise RuntimeError('Fresh marker TF unavailable')
    
    def run_scenario1(self):
        self.scenario_running = True

        target_marker_id = 'scenario.' + self.selected_scenario + '.target_marker_id'
        object_name = 'scenario.' + self.selected_scenario + '.object_name'
        goal_marker_id = 'scenario.' + self.selected_scenario + '.goal_marker_id'
        goal_pose_list = 'scenario.' + self.selected_scenario + '.goal_pose'
        end_pose_list = 'scenario.' + self.selected_scenario + '.end_pose'

        target_marker_id = self.get_parameter(
            target_marker_id).get_parameter_value().integer_value
        object_name = self.get_parameter(
            object_name).get_parameter_value().string_value
        goal_marker_id = self.get_parameter(
            goal_marker_id).get_parameter_value().integer_value
        goal_pose_list = self.get_parameter(
            goal_pose_list).get_parameter_value().double_array_value
        end_pose_list = self.get_parameter(
            end_pose_list).get_parameter_value().double_array_value

        # 1. 초기 위치 설정
        if not self.set_initial_pose():
            self.scenario_running = False
            return

        # 2. A 위치 이동
        self.get_logger().info('Sending navigation goal to A.')

        nav_action_client = ActionClient(
            self, NavigateToPose, 'navigate_to_pose')

        goal_msg = NavigateToPose.Goal()
        goal_msg.pose = self.list_to_pose_stamped(goal_pose_list)

        if not nav_action_client.wait_for_server(timeout_sec=10.0):
            self.get_logger().error('Navigation action server not available!')
            self.scenario_running = False
            return

        send_goal_future = nav_action_client.send_goal_async(goal_msg)

        while not send_goal_future.done():
            time.sleep(0.1)

        goal_handle = send_goal_future.result()

        if not goal_handle.accepted:
            self.get_logger().error('Navigation goal rejected!')
            self.scenario_running = False
            return

        result_future = goal_handle.get_result_async()

        while not result_future.done():
            time.sleep(0.1)

        result = result_future.result()

        if result.status != 4:
            self.get_logger().error('Navigation to A failed!')
            self.scenario_running = False
            return

        self.get_logger().info('Navigation to A completed.')

        # 3. Pick 마커 탐색 및 Parking
        self.set_detector('aruco', True)
        marker_msg = Int32()
        marker_msg.data = target_marker_id

        self.parking_event.clear()
        self.parking_in_progress = True
        self.target_marker_pub.publish(marker_msg)

        if not self.parking_event.wait(timeout=90.0):
            self.get_logger().error('Pick parking timeout.')
            self.scenario_running = False
            return

        self.parking_in_progress = False

        # 4. Pick
        try:
            self.safe_forward()
            since = self.get_clock().now().nanoseconds
            target = self.get_fresh_marker(target_marker_id, since)
        except Exception as e:
            self.get_logger().error(str(e))
            self.get_logger().error('check robot state before restarting Core.')
            return
        pick_msg = String()
        pick_msg.data = (f'pick_virtual:{object_name}:' f'{target.x}:{target.y}:{target.z}')

        self.manipulator_event.clear()
        self.manipulator_pub.publish(pick_msg)

        if not self.manipulator_event.wait(timeout=30.0):
            self.get_logger().error('Pick timeout.')
            self.scenario_running = False
            return

        self.get_logger().info('Pick completed.')
        self.set_detector('aruco', False)

        try:
            self.safe_backup()
        except Exception as e:
            self.get_logger().error(str(e))
            self.get_logger().error(
                'Check robot state before restarting Core.')
            return

        # 5. C 위치 이동
        self.get_logger().info('Sending navigation goal to C.')

        end_goal = NavigateToPose.Goal()
        end_goal.pose = self.list_to_pose_stamped(end_pose_list)

        send_end_future = nav_action_client.send_goal_async(end_goal)

        while not send_end_future.done():
            time.sleep(0.1)

        end_goal_handle = send_end_future.result()

        if not end_goal_handle.accepted:
            self.get_logger().error('Navigation to C rejected!')
            self.scenario_running = False
            return

        end_result_future = end_goal_handle.get_result_async()

        while not end_result_future.done():
            time.sleep(0.1)

        end_result = end_result_future.result()

        if end_result.status != 4:
            self.get_logger().error('Navigation to C failed!')
            self.scenario_running = False
            return

        self.get_logger().info('Navigation to C completed.')

        # 6. Place 마커 탐색 및 Parking
        self.set_detector('aruco', True)
        goal_marker_msg = Int32()
        goal_marker_msg.data = goal_marker_id

        self.parking_event.clear()
        self.parking_in_progress = True
        self.target_marker_pub.publish(goal_marker_msg)

        if not self.parking_event.wait(timeout=90.0):
            self.get_logger().error('Place parking timeout.')
            self.scenario_running = False
            return

        self.parking_in_progress = False

        # 7. Place
        place_msg = String()
        place_msg.data = f'place_target:{object_name}'

        self.manipulator_event.clear()
        self.manipulator_pub.publish(place_msg)

        if not self.manipulator_event.wait(timeout=30.0):
            self.get_logger().error('Place timeout.')
            self.scenario_running = False
            return

        self.get_logger().info('Place completed.')

        # 8. 시나리오 종료
        self.get_logger().info('Scenario completed.')
        self.scenario_running = False

    
    def run_scenario2(self):

        self.scenario_running = True
        motion_started = False
        completed = False

        def wait_future(future, timeout):
            deadline = time.monotonic() + timeout

            while not future.done():
                if not rclpy.ok() or time.monotonic() >= deadline:
                    raise RuntimeError('Response timeout')
                time.sleep(0.1)

            return future.result()

        def navigate(pose_list, name):

            self.get_logger().info(
                f'Sending navigation goal to {name}.')

            goal = NavigateToPose.Goal()
            goal.pose = self.list_to_pose_stamped(pose_list)

            handle = wait_future(
                nav_client.send_goal_async(goal), 10.0)

            if not handle.accepted:
                raise RuntimeError(f'Navigation to {name} rejected')

            try:
                result = wait_future(
                    handle.get_result_async(), 120.0)
            except RuntimeError:
                handle.cancel_goal_async()
                raise

            if result.status != 4:
                raise RuntimeError(f'Navigation to {name} failed')

            self.get_logger().info(
                f'Navigation to {name} completed.')

        def parking(marker_id):

            self.parking_event.clear()
            self.parking_in_progress = True

            self.target_marker_pub.publish(
                Int32(data=marker_id))

            if not self.parking_event.wait(timeout=90.0):
                raise RuntimeError(
                    f'Parking {marker_id} timeout')
            self.parking_in_progress = False

        def manipulate(command):

            self.manipulator_event.clear()

            self.manipulator_pub.publish(
                String(data=f'{command}:{object_name}'))

            if not self.manipulator_event.wait(timeout=30.0):
                raise RuntimeError(f'{command} timeout')

        try:

            # 1. YAML Parameter
            prefix = 'scenario.room2.'

            target_marker_id = self.get_parameter(
                prefix + 'target_marker_id').value

            object_name = self.get_parameter(
                prefix + 'object_name').value

            goal_marker_id = self.get_parameter(
                prefix + 'goal_marker_id').value

            goal_pose_list = self.get_parameter(
                prefix + 'goal_pose').value

            end_pose_list = self.get_parameter(
                prefix + 'end_pose').value

            # 2. Virtual Marker 실행 상태 확인
            if not self.virtual_param_client.wait_for_service(
                timeout_sec=5.0
            ):
                raise RuntimeError('Virtual Marker unavailable')

            req = GetParameters.Request()
            req.names = [
                'test_mode',
                'offset_calibrated',
                'marker_id'
            ]

            response = wait_future(
                self.virtual_param_client.call_async(req), 5.0)

            test_mode = response.values[0].bool_value
            calibrated = response.values[1].bool_value
            marker_id = response.values[2].integer_value

            if test_mode or not calibrated:
                raise RuntimeError(
                    'Virtual Marker calibration required')

            if marker_id != target_marker_id:
                raise RuntimeError('Virtual Marker ID mismatch')
           
            # YOLO 인식 대상 설정
            if not self.yolo_param_client.wait_for_service(
               timeout_sec=5.0
            ):
               raise RuntimeError('YOLO unavailable')

            req = SetParameters.Request()

            req.parameters = [
                   Parameter(
                      'target_class',
                       value=self.target_class
                   ).to_parameter_msg()
            ]

            response = wait_future(
                    self.yolo_param_client.call_async(req), 5.0
            )

            if len(response.results) != 1 or not response.results[0].successful:
               raise RuntimeError('Target class setting failed')

            self.get_logger().info(
                    f'Target object: {self.target_class}'
            )
             
            # 3. 초기 위치 설정
            if not self.set_initial_pose():
                raise RuntimeError('Initial pose failed')

            nav_client = ActionClient(
                self, NavigateToPose, 'navigate_to_pose')

            if not nav_client.wait_for_server(timeout_sec=10.0):
                raise RuntimeError('Nav2 unavailable')

            # 4. B 위치 이동
            motion_started = True
            navigate(goal_pose_list, 'B')

            # 5. Virtual Marker 최초 인식
            self.set_detector('yolo', True)
            self.virtual_status = {}

            selection_since = self.get_clock().now().nanoseconds

            self.virtual_select_pub.publish(
                Int32(data=target_marker_id)
            )

            if not self.wait_virtual_marker(
                target_marker_id,
                selection_since,
                timeout=20.0,
                acquired_since=selection_since
            ):
                raise RuntimeError(
                    'Virtual Marker not detected'
                )

            self.get_logger().info(
                'Virtual Marker coordinate locked.'
            )

            # 6. Virtual Marker Parking
            
            marker_msg = Int32()
            marker_msg.data = target_marker_id

            self.parking_event.clear()

            motion_started = True
            parking_started = True
            self.parking_in_progress = True

            self.target_marker_pub.publish(marker_msg)

            if not self.parking_event.wait(timeout=90.0):
                raise RuntimeError(
                    'Pick parking timeout'
                )

            parking_started = False
            self.parking_in_progress = False

            self.get_logger().info(
                'Virtual Marker parking completed.'
            )

                        # 7. 고정 좌표 기준 Pick

            since = self.get_clock().now().nanoseconds

            target = self.wait_virtual_marker(
                target_marker_id,
                since,
                timeout=5.0,
                acquired_since=selection_since
            )

            if target is None:
                raise RuntimeError(
                    'Locked target TF unavailable'
                )

            x, y, z = target['grasp_ref']

            pick_msg = String()

            pick_msg.data = (
                f'pick_virtual:{object_name}:{x}:{y}:{z}'
            )

            self.manipulator_event.clear()

            self.manipulator_pub.publish(pick_msg)

            if not self.manipulator_event.wait(timeout=30.0):
                raise RuntimeError('Pick timeout')

            self.get_logger().info('Pick completed.')
            self.virtual_select_pub.publish(
                Int32(data=-1)
            )

            self.set_detector('yolo', False)
            self.safe_backup()

            # 8. C 위치 이동
            navigate(end_pose_list, 'C')

            # 9. 실제 ArUco Parking
            self.set_detector('aruco', True)
            parking(goal_marker_id)

            # 10. Place
            manipulate('place_target')

            self.get_logger().info('Place completed.')

            # 11. 종료
            self.get_logger().info('Scenario 2 completed.')
            completed = True

        except Exception as e:

            self.get_logger().error(
                f'Scenario 2 failed: {e}')

            if motion_started:
                self.target_marker_pub.publish(
                    Int32(data=-1))

                self.get_logger().error(
                    'Check robot state before restarting Core.')

        finally:

            self.virtual_select_pub.publish(Int32(data=-1))

            # 주행 이후 실패 시 중복 실행 방지
            self.scenario_running = motion_started and not completed


def main(args=None):
    rclpy.init(args=args)
    node = Core()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
