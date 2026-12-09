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
from nav2_msgs.action import NavigateToPose, NavigateThroughPoses, BackUp
from tf2_ros import Buffer, TransformListener, TransformException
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

        self.parking_result = False
        self.manipulator_result = False

        self.nav_client = ActionClient(
            self, NavigateToPose, '/navigate_to_pose'
        )

        self.nav_through_client = ActionClient(self, NavigateThroughPoses, '/navigate_through_poses')

        # Nav2 Humble collision-checked BackUp action, separate from DWB.
        self.backup_nav_client = ActionClient(self, BackUp, '/backup')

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

    def set_initial_pose_s1(self):
        try:
            if not self.initialized:
                if not self.wait_active(
                    self.amcl_state_client, timeout=25.0
                ):
                    raise RuntimeError('AMCL unavailable')

                if not self.initial_pose_client.wait_for_service(
                    timeout_sec=10.0
                ):
                    raise RuntimeError('Initial pose service unavailable')

                response = self.wait_future(
                    self.initial_pose_client.call_async(
                        Trigger.Request()
                    ), 15.0
                )

                if not response.success:
                    return False

                time.sleep(1.0)

            if not self.nav_client.wait_for_server(
                timeout_sec=30.0
            ):
                raise RuntimeError('Navigation unavailable')

            self.initialized = True
            self.get_logger().info('Initial pose set. Navigation ready.')
            return True

        except Exception as exc:
            self.get_logger().error(str(exc))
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

    def amcl_pose_callback(self, msg):

        self.amcl_pose_stamp = Time.from_msg(
            msg.header.stamp
        ).nanoseconds


    def list_to_pose_stamped(self, pose_list: list, latest_tf=False) -> PoseStamped:
        pose_msg = PoseStamped()
        if not latest_tf:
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
                for name in tuple(self.active_detectors):
                    try:
                        self.set_detector(name, False)
                    except Exception as e:
                        self.get_logger().error(str(e))
                        self.scenario_running = True
            finally:
                self.perception_worker_active = False
    
    
    def wait_forward_stationary(self):
        # Ensure the base has actually stopped before starting the arm.
        # Three distinct fresh TF observations, two stationary intervals.
        deadline = time.monotonic() + 1.2
        prev = None
        stable = 0
        while rclpy.ok() and time.monotonic() < deadline:
            try:
                tf = self.tf_buffer.lookup_transform('odom', 'base_link', Time())
                ns = Time.from_msg(tf.header.stamp).nanoseconds
                age = (self.get_clock().now().nanoseconds - ns) / 1e9
                p, q = tf.transform.translation, tf.transform.rotation
                xy = (p.x, p.y)
                quat = (q.x, q.y, q.z, q.w)
                norm = math.sqrt(sum(v*v for v in quat))
                if (-0.05 <= age <= 0.25 and all(math.isfinite(v) for v in xy + quat)
                        and 0.9 <= norm <= 1.1):
                    quat = tuple(v / norm for v in quat)
                    if prev is None:
                        prev = (ns, xy, quat)
                    elif ns > prev[0] and ns - prev[0] >= 80_000_000:
                        dt = (ns - prev[0]) / 1e9
                        speed = math.hypot(xy[0]-prev[1][0], xy[1]-prev[1][1]) / dt
                        dot = abs(sum(a*b for a,b in zip(quat, prev[2])))
                        angular = 2.0 * math.acos(min(1.0, dot)) / dt
                        stable = stable + 1 if speed <= 0.01 and angular <= 0.05 else 0
                        prev = (ns, xy, quat)
                        if stable >= 2:
                            return True
                else:
                    prev, stable = None, 0
            except TransformException:
                prev, stable = None, 0
            time.sleep(0.10)
        return False

    def nav2_backup_from_a(self, area='A'):
        # Retreat while retaining the current heading before entering the H corridor.
        # Never retry a collision-blocked Nav2 backup with a blind velocity command.
        client = self.backup_nav_client
        if not client.wait_for_server(timeout_sec=3.0):
            self.get_logger().warn('Nav2 BackUp unavailable; no backup motion issued')
            return False

        goal = BackUp.Goal()
        goal.target.x = -0.40 if area == 'A' else -0.20
        goal.speed = 0.10 if area == 'A' else 0.05
        goal.time_allowance.sec = 12 if area == 'A' else 8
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
            raise RuntimeError(f'{area} Nav2 BackUp acceptance unknown')
        if not handle.accepted:
            return False
        result_future = handle.get_result_async()
        try:
            result = self.wait_future(result_future, 15.0 if area == 'A' else 10.0)
        except TimeoutError:
            self.wait_future(handle.cancel_goal_async(), 3.0)
            result = self.wait_future(result_future, 5.0)
        if result.status not in (GoalStatus.STATUS_SUCCEEDED,
                                 GoalStatus.STATUS_ABORTED,
                                 GoalStatus.STATUS_CANCELED):
            raise RuntimeError(f'{area} Nav2 BackUp termination unknown')
        ok = result.status == GoalStatus.STATUS_SUCCEEDED
        self.get_logger().info(f'{area} Nav2 BackUp {abs(goal.target.x)*100:.0f}cm: {ok}')
        return ok

    def navigate_c_via_corridor(self, end_pose):
        from ament_index_python.packages import get_package_share_directory
        from pathlib import Path
        client = self.nav_through_client
        bt = Path(get_package_share_directory('my_first_pkg')) / 'pkg_tools/param/navigate_h_corridor.xml'
        if not bt.is_file() or not client.wait_for_server(timeout_sec=3.0):
            self.get_logger().warn('H corridor action/BT unavailable; try final C once')
            return self.navigate_step(end_pose, 'C', latest_tf=True)
        waypoints = ((-0.135, 0.45), (-0.135, -0.45))
        goal = NavigateThroughPoses.Goal()
        goal.poses = [self.list_to_pose_stamped(p, latest_tf=True) for p in (
            [-0.135, 0.45, 0.0, 0.0, 0.0, 0.0, 1.0],
            [-0.135, -0.45, 0.0, 0.0, 0.0, 0.0, 1.0], end_pose)]
        goal.behavior_tree = str(bt)
        # Native action feedback, no separate TF lookup or polling loop.
        stats = {'last': -1.0, 'remaining': None, 'dist': [math.inf, math.inf]}
        def feedback(msg):
            now = time.monotonic()
            f = msg.feedback
            remaining = int(f.number_of_poses_remaining)
            if remaining in (1,2,3) and remaining != stats['remaining']:
                stats['remaining'] = remaining
                self.get_logger().info(f'H corridor BT: {remaining} goals remaining')
            if now - stats['last'] < 0.20:
                return
            stats['last'] = now
            p = f.current_pose
            if p.header.frame_id.lstrip('/') != 'map':
                return
            x, y = p.pose.position.x, p.pose.position.y
            if not (math.isfinite(x) and math.isfinite(y)):
                return
            for i, (wx,wy) in enumerate(waypoints):
                d = math.hypot(x-wx, y-wy)
                if d <= 0.12 and stats['dist'][i] > 0.12:
                    self.get_logger().info(f'H waypoint {i+1}: observed within 12cm')
                stats['dist'][i] = min(d, stats['dist'][i])
        ok = self.navigate_action(client, goal, 'H corridor -> C', feedback_callback=feedback)
        self.get_logger().info(f'H corridor closest feedback distances: {stats["dist"]}; remaining={stats["remaining"]}')
        if not ok:
            self.get_logger().warn('H corridor failed; try final C once')
            return self.navigate_step(end_pose, 'C', latest_tf=True)
        if any(d > 0.12 for d in stats['dist']) or stats['remaining'] != 1:
            self.get_logger().warn('C action succeeded but waypoint feedback evidence incomplete; no repeat navigation')
        return True

    def navigate_step(self, pose_list, name, max_attempts=1, latest_tf=False):
        if latest_tf and not self.nav_client.wait_for_server(timeout_sec=10.0):
            return False
        for attempt in range(1, max_attempts+1):
            if not rclpy.ok():
                return False
            self.get_logger().info(f'Sending navigation goal to {name} ({attempt}/{max_attempts})')
            goal = NavigateToPose.Goal()
            goal.pose = self.list_to_pose_stamped(pose_list, latest_tf=latest_tf)
            # navigate_action raises on unknown acceptance or termination.
            # Never catch that here; only a known terminal failure can be retried.
            if self.navigate_action(self.nav_client, goal, name):
                return True
            if attempt < max_attempts:
                time.sleep(1.0)
        return False

    def navigate_action(self, client, goal, name, feedback_callback=None):
        future = (client.send_goal_async(goal, feedback_callback=feedback_callback)
                  if feedback_callback is not None else client.send_goal_async(goal))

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
        
    
    def approach(self, area, marker, command, object_name, record, acquired_since=None):
        self.parking_result = False
        self.parking_event.clear()
        self.parking_in_progress = True
        self.target_marker_pub.publish(Int32(data=marker))

        if not self.parking_event.wait(timeout=90.0):
            raise RuntimeError(f'{area}: Parking completion unknown; stop requested')

        self.parking_in_progress = False
        if not record(f'{area} Parking+Forward', self.parking_result):
            if not self.wait_forward_stationary():
                raise RuntimeError(f'{area}: base termination unknown')
            return

        # The virtual source retains its existing acquisition validity gate.
        if acquired_since is not None:
            since = self.get_clock().now().nanoseconds
            valid = self.wait_virtual_marker(marker, since, timeout=2.0,
                                             acquired_since=acquired_since)
            if not record(f'{area} target acquisition', valid is not None):
                return

        self.manipulator_result = False
        self.manipulator_event.clear()
        self.manipulator_pub.publish(String(data=f'{command}:{object_name}'))
        if not self.manipulator_event.wait(timeout=180.0):
            raise RuntimeError(f'{area}: Manipulator termination unknown; base inhibited')
        record(f'{area} {command}', self.manipulator_result)

    def run_scenario1(self):
        self.scenario_running = True
        failures = []
        prefix = 'scenario.room1.'
        marker, goal_marker, object_name, a_pose, c_pose = [
            self.get_parameter(prefix + name).value for name in
            ('target_marker_id','goal_marker_id','object_name','goal_pose','end_pose')]
        def record(name, ok):
            if not ok:
                failures.append(name)
                self.get_logger().warn(f'{name} failed. Continue.')
            return ok
        def detector(enabled):
            try:
                self.set_detector('aruco', enabled)
            except Exception as exc:
                record('ArUco detector', False)
                self.get_logger().warn(str(exc))
        self.initialized = False
        if not self.set_initial_pose_s1():
            self.scenario_running = False
            return
        a_reached = record('Navigation A', self.navigate_step(a_pose, 'A', max_attempts=3, latest_tf=True))
        if a_reached:
            detector(True)
            self.approach('A', marker, 'pick_target', object_name, record)
            # A known planning failure permits backup; unknown execution raises earlier.
            detector(False)
            record('Backup', self.nav2_backup_from_a())
        c_reached = record(
            'Navigation C',
            self.navigate_c_via_corridor(c_pose) if a_reached
            else self.navigate_step(c_pose, 'C', latest_tf=True)
        )
        if c_reached:
            detector(True)
            self.approach('C', goal_marker, 'place_target', object_name, record)
            detector(False)
        self.target_marker_pub.publish(Int32(data=-1))
        if failures:
            self.get_logger().warn(f'Scenario finished with failures: {failures}')
        else:
            self.get_logger().info('Scenario completed successfully.')
        self.scenario_running = False
    
    def run_scenario2(self):
        """B (YOLO/SAM2 + Virtual Marker) -> C (real ArUco)."""
        self.scenario_running = True
        failures = []

        def record(name, ok):
            if not ok:
                failures.append(name)
                self.get_logger().warn(f'{name} failed. Continue.')
            return ok

        prefix = 'scenario.room2.'
        marker = self.get_parameter(prefix + 'target_marker_id').value
        object_name = self.get_parameter(prefix + 'object_name').value
        goal_marker = self.get_parameter(prefix + 'goal_marker_id').value
        b_pose = self.get_parameter(prefix + 'goal_pose').value
        c_pose = self.get_parameter(prefix + 'end_pose').value

        # Keep the original calibration and YOLO readiness gates.
        if marker != 200:
            raise RuntimeError('Scenario 2 requires Virtual Marker 200')
        if not self.virtual_param_client.wait_for_service(timeout_sec=5.0):
            raise RuntimeError('Virtual Marker unavailable; check enable_scenario2')
        req = GetParameters.Request()
        req.names = ['test_mode', 'offset_calibrated', 'marker_id']
        response = self.wait_future(self.virtual_param_client.call_async(req), 5.0)
        if len(response.values) != 3:
            raise RuntimeError('Virtual Marker parameter response invalid')
        if (response.values[0].bool_value or
                not response.values[1].bool_value or
                response.values[2].integer_value != marker):
            raise RuntimeError('Virtual Marker calibration or marker ID invalid')

        if not self.yolo_param_client.wait_for_service(timeout_sec=5.0):
            raise RuntimeError('YOLO unavailable')
        req = SetParameters.Request()
        req.parameters = [Parameter('target_class', value=self.target_class).to_parameter_msg()]
        response = self.wait_future(self.yolo_param_client.call_async(req), 5.0)
        if len(response.results) != 1 or not response.results[0].successful:
            raise RuntimeError('Target class setting failed')

        if not self.set_initial_pose():
            self.get_logger().warn('Scenario 2 initial pose failed')
            self.scenario_running = False
            return

        try:
            if record('Navigation B', self.navigate_step(b_pose, 'B')):
                self.virtual_status = {}
                selection_since = self.get_clock().now().nanoseconds
                self.virtual_select_pub.publish(Int32(data=marker))
                self.set_detector('yolo', True)

                self.approach('B', marker, 'pick_virtual_direct', object_name,
                              record, acquired_since=selection_since)

                # Manipulator timeout or unknown execution raises before this point.
                self.virtual_select_pub.publish(Int32(data=-1))
                self.set_detector('yolo', False)
                record('B Backup', self.nav2_backup_from_a('B'))

            # B and C are on the same lower side of the H map.
            # No A->C corridor waypoints, no intermediate orientation goals.
            if record('Navigation C', self.navigate_step(c_pose, 'C')):
                self.set_detector('aruco', True)
                self.approach('C', goal_marker, 'place_physical', object_name, record)
                self.set_detector('aruco', False)

            if failures:
                self.get_logger().warn(f'Scenario 2 finished with failures: {failures}')
            else:
                self.get_logger().info('Scenario 2 completed successfully.')
            self.scenario_running = False
        finally:
            # The outer run_with_perception handler preserves the fatal/unknown
            # execution latch and disables detectors. Do not clear that latch here.
            self.virtual_select_pub.publish(Int32(data=-1))
            if not self.parking_in_progress:
                self.target_marker_pub.publish(Int32(data=-1))


def main(args=None):
    rclpy.init(args=args)
    node = Core()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
