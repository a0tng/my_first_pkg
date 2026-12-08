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
from rcl_interfaces.srv import GetParameters

from geometry_msgs.msg import PoseStamped
from nav2_msgs.action import NavigateToPose, BackUp
from tf2_ros import Buffer, TransformListener, TransformException
from rclpy.qos import qos_profile_sensor_data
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
from geometry_msgs.msg import PoseWithCovarianceStamped
from lifecycle_msgs.srv import GetState
from std_srvs.srv import SetBool
from rclpy.qos import (QoSProfile,ReliabilityPolicy,DurabilityPolicy)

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
        self.motion_event = threading.Event()

        self.parking_result = False
        self.manipulator_result = False
        self.motion_result = False

        self.nav_client = ActionClient(
            self, NavigateToPose, '/navigate_to_pose'
        )

        # Nav2 Humble collision-checked BackUp action, separate from DWB.
        self.backup_nav_client = ActionClient(self, BackUp, '/backup')

        self.motion_client = self.create_client(
            SetBool, '/parking_motion'
        )

        self.stop_client = self.create_client(
            Trigger, '/parking_stop'
        )

        self.motion_sub = self.create_subscription(
            Bool,
            '/parking_motion_done',
            self.motion_callback,
            10
        )

        self.amcl_state_client = self.create_client(
            GetState, '/amcl/get_state'
        )

        self.bt_state_client = self.create_client(
            GetState, '/bt_navigator/get_state'
        )

        self.amcl_pose_stamp = -1
        self.initialized = False

        self.amcl_pose_sub = self.create_subscription(
            PoseWithCovarianceStamped,
            '/amcl_pose',
            self.amcl_pose_callback,
            QoSProfile(
                depth=1,
                reliability=ReliabilityPolicy.RELIABLE,
                durability=DurabilityPolicy.TRANSIENT_LOCAL
            )
        )

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(
            self.tf_buffer, self
        )

        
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
        
    
    def wait_future(self, future, timeout):

        deadline = time.monotonic() + timeout

        while rclpy.ok():

            if future.done():
                return future.result()

            if time.monotonic() >= deadline:
                raise TimeoutError('Response timeout')

            time.sleep(0.05)

        raise RuntimeError('ROS shutdown')

    def wait_active(self, client, timeout=15.0):

        deadline = time.monotonic() + timeout

        while rclpy.ok() and time.monotonic() < deadline:

            if client.wait_for_service(timeout_sec=0.5):

                try:
                    response = self.wait_future(
                        client.call_async(GetState.Request()),
                        1.0
                    )

                    if response.current_state.label == 'active':
                        return True

                except TimeoutError:
                    pass

            time.sleep(0.1)

        return False

    def set_initial_pose(self):

        try:

            # 1. AMCL 준비 확인
            if not self.wait_active(self.amcl_state_client):
                raise RuntimeError('AMCL unavailable')

            if not self.initialized:

                if not self.initial_pose_client.wait_for_service(
                    timeout_sec=5.0
                ):
                    raise RuntimeError('Initial pose service unavailable')

                self.get_logger().info(
                    'Setting initial pose...'
                )

                pose_received = False

                # 초기 위치 메시지 전달 실패에 대비하여 최대 2회
                # LLM을 다시 입력하는 것이 아니라 내부에서 처리한다.
                for _ in range(2):

                    previous_stamp = self.amcl_pose_stamp

                    sent_stamp = (
                        self.get_clock().now().nanoseconds
                    )

                    response = self.wait_future(
                        self.initial_pose_client.call_async(
                            Trigger.Request()
                        ),
                        5.0
                    )

                    if not response.success:
                        continue

                    deadline = time.monotonic() + 5.0

                    while rclpy.ok() and time.monotonic() < deadline:

                        if (
                            self.amcl_pose_stamp > previous_stamp
                            and self.amcl_pose_stamp >= sent_stamp - 1000000000
                        ):
                            pose_received = True
                            break

                        time.sleep(0.05)

                    if pose_received:
                        break

                if not pose_received:
                    raise RuntimeError('AMCL pose not received')

            # 2. 실제 map -> base_link TF 확인
            deadline = time.monotonic() + 5.0

            while rclpy.ok() and time.monotonic() < deadline:

                try:
                    tf = self.tf_buffer.lookup_transform(
                        'map',
                        'base_link',
                        Time()
                    )

                    age = (
                        self.get_clock().now().nanoseconds
                        - Time.from_msg(tf.header.stamp).nanoseconds
                    ) / 1e9

                    if -1.5 <= age <= 1.0:
                        break

                except TransformException:
                    pass

                time.sleep(0.05)

            else:
                raise RuntimeError('Localization TF unavailable')

            # 3. Navigation 준비 확인
            if not self.wait_active(self.bt_state_client):
                raise RuntimeError('BT Navigator unavailable')

            if not self.nav_client.wait_for_server(
                timeout_sec=5.0
            ):
                raise RuntimeError('Navigation unavailable')

            self.initialized = True

            self.get_logger().info(
                'Initial localization and Nav2 ready.'
            )

            return True

        except Exception as e:

            self.get_logger().error(str(e))
            return False


    
    def parking_callback(self, msg: Bool):

        self.parking_result = msg.data
        self.parking_event.set()

        self.get_logger().info(
            f'Parking result: {msg.data}'
        )

    def manipulator_callback(self, msg: Bool):

        self.manipulator_result = msg.data
        self.manipulator_event.set()

        self.get_logger().info(
            f'Manipulator result: {msg.data}'
        )

    def motion_callback(self, msg: Bool):

        self.motion_result = msg.data
        self.motion_event.set()

        self.get_logger().info(
            f'Motion result: {msg.data}'
        )

    def amcl_pose_callback(self, msg):

        self.amcl_pose_stamp = Time.from_msg(
            msg.header.stamp
        ).nanoseconds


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
    
    
    def stop_parking(self):

        if not self.stop_client.wait_for_service(
            timeout_sec=2.0
        ):
            raise RuntimeError('Parking stop unavailable')

        response = self.wait_future(
            self.stop_client.call_async(Trigger.Request()),
            2.0
        )

        if not response.success:
            raise RuntimeError('Parking stop failed')

    def timed_motion(self, forward):

        if not self.motion_client.wait_for_service(
            timeout_sec=3.0
        ):
            raise RuntimeError('Motion controller unavailable')

        self.motion_result = False
        self.motion_event.clear()

        req = SetBool.Request()
        req.data = forward

        name = 'Forward' if forward else 'Backup'

        self.get_logger().info(f'Starting {name}')

        try:
            response = self.wait_future(
                self.motion_client.call_async(req),
                3.0
            )

        except TimeoutError:
            self.stop_parking()
            raise RuntimeError(
                f'{name} acceptance unknown'
            )

        if not response.success:
            self.stop_parking()
            return False

        if not self.motion_event.wait(timeout=5.0):

            self.stop_parking()

            self.get_logger().warn(
                f'{name} timeout'
            )

            return False

        return self.motion_result

    
    def safe_forward(self):

        before = self.get_base_xy()

        ok = self.timed_motion(True)

        after = self.get_base_xy()

        if before is not None and after is not None:

            distance = (
                (after[0] - before[0]) ** 2
                + (after[1] - before[1]) ** 2
            ) ** 0.5

            self.get_logger().info(
                f'Forward displacement: '
                f'{distance * 100:.1f} cm '
                f'(nominal: 6.0 cm)'
            )

        else:

            self.get_logger().warn(
                'Forward displacement unavailable'
            )

        return ok

    def safe_backup(self):

        before = self.get_base_xy()

        ok = self.timed_motion(False)

        after = self.get_base_xy()

        # 후진 명령만 나가고 실제로 움직이지 않은 경우 확인
        if before is not None and after is not None:

            distance = (
                (after[0] - before[0]) ** 2
                + (after[1] - before[1]) ** 2
            ) ** 0.5

            if distance < 0.02:
                return False

        return ok

    def get_base_xy(self):

        try:
            tf = self.tf_buffer.lookup_transform(
                'odom', 'base_link', Time()
            )

            age = (
                self.get_clock().now().nanoseconds
                - Time.from_msg(tf.header.stamp).nanoseconds
            ) / 1e9

            if not -0.05 <= age <= 0.5:
                return None

            p = tf.transform.translation

            return p.x, p.y

        except TransformException:
            return None
    
    def park(self, marker_id):

        self.parking_result = False
        self.parking_event.clear()
        self.parking_in_progress = True

        self.target_marker_pub.publish(
            Int32(data=marker_id)
        )

        # 실물: 정면 3초 + 제한 탐색 최대 12초 + Parking 15초 + 여유 2초
        # Virtual Marker는 기존 20초 유지
        timeout = 20.0 if marker_id == 200 else 32.0
        if not self.parking_event.wait(timeout=timeout):

            self.stop_parking()
            self.parking_in_progress = False

            self.get_logger().warn(
                'Parking timeout. Continue to Forward.'
            )

            return False

        self.parking_in_progress = False

        return self.parking_result

    def get_locked_object(self, marker_id):

        since = self.get_clock().now().nanoseconds

        deadline = time.monotonic() + 2.0

        while rclpy.ok() and time.monotonic() < deadline:

            try:

                tf = self.tf_buffer.lookup_transform(
                    'base_footprint',
                    f'locked_object_{marker_id}',
                    Time()
                )

                stamp = Time.from_msg(
                    tf.header.stamp
                ).nanoseconds

                age = (
                    self.get_clock().now().nanoseconds
                    - stamp
                ) / 1e9

                if stamp >= since and 0.0 <= age <= 0.5:

                    return tf.transform.translation

            except TransformException:
                pass

            time.sleep(0.05)

        return None
    
    def nav2_backup_from_a(self):
        # Retreat while retaining the current heading before entering the H corridor.
        # Never retry a collision-blocked Nav2 backup with a blind velocity command.
        client = self.backup_nav_client
        if not client.wait_for_server(timeout_sec=3.0):
            self.get_logger().warn('Nav2 BackUp unavailable; using existing guarded Backup')
            return self.safe_backup()

        goal = BackUp.Goal()
        goal.target.x = -0.20
        goal.speed = 0.05
        goal.time_allowance.sec = 8
        future = client.send_goal_async(goal)
        try:
            handle = self.wait_future(future, 5.0)
        except TimeoutError:
            def cancel_late(f):
                try:
                    h = f.result()
                    if h and h.accepted:
                        h.cancel_goal_async()
                except Exception:
                    pass
            future.add_done_callback(cancel_late)
            raise RuntimeError('A Nav2 BackUp acceptance unknown')
        if not handle.accepted:
            return False
        result_future = handle.get_result_async()
        try:
            result = self.wait_future(result_future, 10.0)
        except TimeoutError:
            self.wait_future(handle.cancel_goal_async(), 3.0)
            result = self.wait_future(result_future, 5.0)
        if result.status not in (GoalStatus.STATUS_SUCCEEDED,
                                 GoalStatus.STATUS_ABORTED,
                                 GoalStatus.STATUS_CANCELED):
            raise RuntimeError('A Nav2 BackUp termination unknown')
        ok = result.status == GoalStatus.STATUS_SUCCEEDED
        self.get_logger().info(f'A Nav2 BackUp 20cm: {ok}')
        return ok

    def navigate_c_via_corridor(self, end_pose):
        # Static map checked: map.pgm blob 288a1592333307adb352657c5d643909090404bd.
        # Approach the central opening facing south; leave it facing east.
        # Keep final C marker-facing orientation unchanged.
        route = (
            ('H entry', [-0.135, 0.45, 0.0, 0.0, 0.0, -0.70710678, 0.70710678]),
            ('H exit', [-0.135, -0.45, 0.0, 0.0, 0.0, 0.0, 1.0]),
        )
        for name, pose in route:
            if not self.navigate_step(pose, name):
                self.get_logger().warn(f'{name} failed; try final C goal once')
                break
        return self.navigate_step(end_pose, 'C')

    def navigate_step(self, pose_list, name):

        self.get_logger().info(
            f'Sending navigation goal to {name}'
        )

        goal = NavigateToPose.Goal()
        goal.pose = self.list_to_pose_stamped(pose_list)

        future = self.nav_client.send_goal_async(goal)

        try:
            handle = self.wait_future(future, 5.0)

        except TimeoutError:

            # 응답이 늦게 도착해도 이전 목표가 실행되지 않도록 취소
            def cancel_late(f):
                try:
                    h = f.result()
                    if h and h.accepted:
                        h.cancel_goal_async()
                except Exception:
                    pass

            future.add_done_callback(cancel_late)

            raise RuntimeError(
                f'Navigation to {name}: acceptance unknown'
            )

        if not handle.accepted:
            return False

        result_future = handle.get_result_async()

        try:
            result = self.wait_future(
                result_future, 120.0
            )

        except TimeoutError:

            self.wait_future(
                handle.cancel_goal_async(), 3.0
            )

            # 이전 Nav2 동작이 실제로 끝났는지 확인
            result = self.wait_future(
                result_future, 5.0
            )

        if result.status not in (
            GoalStatus.STATUS_SUCCEEDED,
            GoalStatus.STATUS_ABORTED,
            GoalStatus.STATUS_CANCELED
        ):
            raise RuntimeError(
                'Navigation termination unknown'
            )

        ok = (
            result.status == GoalStatus.STATUS_SUCCEEDED
        )

        self.get_logger().info(
            f'Navigation to {name}: {ok}'
        )

        return ok
        
    
    def manipulate_step(self, command, object_name, marker_id):

        point = self.get_locked_object(marker_id)

        if point is None:

            self.get_logger().warn(
                f'{command}: object coordinate unavailable'
            )

            return False

        self.manipulator_result = False
        self.manipulator_event.clear()

        msg = String()

        msg.data = (
            f'{command}:{object_name}:'
            f'{point.x}:{point.y}:{point.z}'
        )

        self.manipulator_pub.publish(msg)

        if not self.manipulator_event.wait(timeout=60.0):
            raise RuntimeError(
                'Manipulator completion unknown. Stop base motion.'
            )

        return self.manipulator_result
    
    def run_scenario1(self):

        self.scenario_running = True

        failures = []

        prefix = 'scenario.room1.'

        target_marker_id = self.get_parameter(
            prefix + 'target_marker_id'
        ).value

        goal_marker_id = self.get_parameter(
            prefix + 'goal_marker_id'
        ).value

        object_name = self.get_parameter(
            prefix + 'object_name'
        ).value

        goal_pose = self.get_parameter(
            prefix + 'goal_pose'
        ).value

        end_pose = self.get_parameter(
            prefix + 'end_pose'
        ).value

        def record(name, success):

            if not success:

                failures.append(name)

                self.get_logger().warn(
                    f'{name} failed. Continue.'
                )

        def detector(enabled):

            try:
                self.set_detector('aruco', enabled)

            except Exception as e:
                failures.append('ArUco detector')
                self.get_logger().warn(str(e))

        # =====================================
        # 1. 초기 위치 설정
        # =====================================

        if not self.set_initial_pose():

            self.scenario_running = False
            return

        # =====================================
        # 2. A 구역 이동
        # =====================================

        a_reached = self.navigate_step(goal_pose, 'A')
        if a_reached:

            detector(True)

            # =================================
            # 3. Parking
            # =================================

            record(
                'A Parking',
                self.park(target_marker_id)
            )

            # =================================
            # 4. Forward
            # Parking 성공 여부와 무관
            # =================================

            record(
                'Forward',
                self.safe_forward()
            )

            # =================================
            # 5. Pick
            # Forward 성공 여부와 무관
            # =================================

            record(
                'Pick',
                self.manipulate_step(
                    'pick_physical',
                    object_name,
                    target_marker_id
                )
            )

            # =================================
            # 6. Backup
            # Pick 성공 여부와 무관
            # =================================

            record(
                'Backup',
                self.nav2_backup_from_a()
            )

            detector(False)

        else:

            failures.append('Navigation A')

        # =====================================
        # 7. C 구역 이동
        # Backup 성공 여부와 무관
        # =====================================

        c_reached = (self.navigate_c_via_corridor(end_pose) if a_reached
                     else self.navigate_step(end_pose, 'C'))
        if c_reached:

            detector(True)

            # =================================
            # 8. Place Parking
            # =================================

            record(
                'C Parking',
                self.park(goal_marker_id)
            )

            # =================================
            # 9. Place 이전 Forward
            # =================================

            record(
                'Place Forward',
                self.safe_forward()
            )

            # =================================
            # 10. Place
            # =================================

            record(
                'Place',
                self.manipulate_step(
                    'place_physical',
                    object_name,
                    goal_marker_id
                )
            )

            detector(False)

        else:

            failures.append('Navigation C')

        # =====================================
        # 11. 종료
        # =====================================

        self.target_marker_pub.publish(
            Int32(data=-1)
        )

        if failures:

            self.get_logger().warn(
                f'Scenario finished with failures: {failures}'
            )

        else:

            self.get_logger().info(
                'Scenario completed successfully.'
            )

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

            if (not self.parking_event.wait(timeout=20.0) or not self.parking_result):
                raise RuntimeError(
                    f'Parking {marker_id} timeout')
            self.parking_in_progress = False

        def manipulate(command):

            self.manipulator_event.clear()

            self.manipulator_pub.publish(
                String(data=f'{command}:{object_name}'))

            if (not self.manipulator_event.wait(timeout=60.0) or not self.manipulator_result):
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

            if (not self.parking_event.wait(timeout=20.0) or not self.parking_result):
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

            if (not self.manipulator_event.wait(timeout=60.0) or not self.manipulator_result):
                raise RuntimeError('Pick timeout')

            self.get_logger().info('Pick completed.')
            self.virtual_select_pub.publish(
                Int32(data=-1)
            )

            self.set_detector('yolo', False)
            if not self.safe_backup():
              self.get_logger().warn('Backup failed. Continue navigation.')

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
