#ros2 launch my_first_pkg core_node.launch.py
#ros2 run rqt_image_view rqt_image_view

#ros2 launch turtlebot3_manipulation_bringup hardware.launch.py
#ros2 run camera_ros camera_node --ros-args \
#-p format:='RGB888' -p width:=320 -p height:=240 \
#-p camera_info_url:=file:///home/ung/.ros/camera_info/pi_camera_320x240.yaml
import threading
import time
import json
from rcl_interfaces.srv import GetParameters

from geometry_msgs.msg import PoseStamped
from nav2_msgs.action import NavigateToPose
import rclpy
from rclpy.action import ActionClient
from rclpy.node import Node
from std_msgs.msg import Bool
from std_msgs.msg import Int32
from std_msgs.msg import String
from std_srvs.srv import Trigger
from rclpy.executors import SingleThreadedExecutor
from rclpy.parameter import Parameter
from action_msgs.msg import GoalStatus
from lifecycle_msgs.srv import GetState
from tf2_ros import Buffer, TransformListener
from rcl_interfaces.srv import SetParameters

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
        
        self.target_class = 'cup'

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

        self.selected_scenario = None
        self.scenario_running = False
        self.parking_event = threading.Event()
        self.manipulator_event = threading.Event()

    def scenario_callback(self, msg: String):

        if self.scenario_running:
            self.get_logger().info(
                'A scenario is already running.')
            return

        scenario = msg.data.strip()

        if scenario in ('room1', 'room4'):
            target = self.run_scenario1

        elif scenario in ('room2', 'room3'):
            self.target_class = {
                'room2': 'cup',
                'room3': 'bottle'
            }[scenario]

            target = self.run_scenario2

        else:
            self.get_logger().warn('Invalid scenario')
            return

        self.selected_scenario = scenario
        self.scenario_running = True

        self.get_logger().info(
            f'Selected scenario: {scenario}')

        thread = threading.Thread(target=target)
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

    def navigate(self, pose_list):
    
                nav_node = rclpy.create_node(
                    'scenario2_navigation',
                    use_global_arguments=False,
                    parameter_overrides=[
                        Parameter('use_sim_time', value=True)
                    ]
                )
    
                nav_client = ActionClient(
                    nav_node,
                    NavigateToPose,
                    '/navigate_to_pose'
                )
    
                state_client = nav_node.create_client(
                    GetState,
                    '/bt_navigator/get_state'
                )
    
                tf_buffer = Buffer(node=nav_node)
    
                tf_listener = TransformListener(
                    tf_buffer,
                    nav_node,
                    spin_thread=False
                )
    
                executor = SingleThreadedExecutor()
    
                executor.add_node(nav_node)
    
                def wait_future(future, timeout):
    
                    deadline = time.monotonic() + timeout
    
                    while rclpy.ok() and not future.done():
    
                        if time.monotonic() >= deadline:
                            raise RuntimeError(
                                'Future timeout'
                            )
    
                        executor.spin_once(timeout_sec=0.1)
    
                    if not rclpy.ok():
                        raise RuntimeError('ROS shutdown')
    
                    return future.result()
    
                try:
    
                    # 1. Nav2 활성화 확인
    
                    deadline = time.monotonic() + 30.0
    
                    while rclpy.ok():
    
                        if time.monotonic() >= deadline:
                            raise RuntimeError(
                                'Nav2 activation timeout'
                            )
    
                        if not state_client.wait_for_service(
                            timeout_sec=1.0
                        ):
                            continue
    
                        state = wait_future(
                            state_client.call_async(
                                GetState.Request()
                            ),
                            3.0
                        )
    
                        if state.current_state.label == 'active':
                            break
    
                        executor.spin_once(timeout_sec=0.1)
    
                    # 2. TF 연결 확인
    
                    deadline = time.monotonic() + 15.0
    
                    while not tf_buffer.can_transform(
                        'map',
                        'base_link',
                        rclpy.time.Time()
                    ):
    
                        if not rclpy.ok():
                            raise RuntimeError('ROS shutdown')
    
                        if time.monotonic() >= deadline:
                            raise RuntimeError(
                                'Map to base_link TF unavailable'
                            )
    
                        executor.spin_once(timeout_sec=0.1)
    
                    # 3. Navigation 서버 확인
    
                    if not nav_client.wait_for_server(
                        timeout_sec=10.0
                    ):
                        raise RuntimeError(
                            'Navigation server unavailable'
                        )
    
                    # 4. Goal 전달
    
                    goal_msg = NavigateToPose.Goal()
    
                    goal_msg.pose = self.list_to_pose_stamped(
                        pose_list
                    )
    
                    goal_handle = wait_future(
                        nav_client.send_goal_async(goal_msg),
                        10.0
                    )
    
                    if not goal_handle.accepted:
                        raise RuntimeError(
                            'Navigation goal rejected'
                        )
    
                    # 5. Navigation 완료 대기
    
                    result_future = goal_handle.get_result_async()
    
                    try:
    
                        result = wait_future(
                            result_future,
                            120.0
                        )
    
                    except RuntimeError:
    
                        if rclpy.ok():
                            wait_future(
                                goal_handle.cancel_goal_async(),
                                5.0
                            )
    
                            wait_future(
                                result_future,
                                5.0
                            )
    
                        raise
    
                    if result.status != GoalStatus.STATUS_SUCCEEDED:
    
                        raise RuntimeError(
                            f'Navigation failed: {result.status}'
                        )
    
                    self.get_logger().info(
                        'Navigation completed.'
                    )
    
                finally:
    
                    executor.remove_node(nav_node)
                    executor.shutdown()
    
                    nav_client.destroy()
                    nav_node.destroy_node()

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

        if not self.set_initial_pose():
            self.scenario_running = False
            return

        marker_msg = Int32()
        marker_msg.data = target_marker_id
        self.parking_event.clear()
        self.target_marker_pub.publish(marker_msg)

        if not self.parking_event.wait(timeout=90.0):
            self.get_logger().error('Parking did not complete within timeout.')
            self.scenario_running = False
            return

        pick_msg = String()
        pick_msg.data = f'pick_target:{object_name}'
        self.manipulator_event.clear()
        self.manipulator_pub.publish(pick_msg)

        if not self.manipulator_event.wait(timeout=30.0):
            self.get_logger().error('Manipulator pick_target did not complete within timeout.')
            self.scenario_running = False
            return
        self.get_logger().info('Manipulator pick_target completed.')

        self.get_logger().info('Sending navigation goal to target location.')
        nav_action_client = ActionClient(self, NavigateToPose, 'navigate_to_pose')
        goal_msg = NavigateToPose.Goal()
        goal_msg.pose = self.list_to_pose_stamped(end_pose_list)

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

        self.get_logger().info('Navigation goal accepted, waiting for result...')
        result_future = goal_handle.get_result_async()
        while not result_future.done():
            time.sleep(0.1)

        result = result_future.result()
        if result.status != 4:
            self.get_logger().error('Navigation failed!')
            self.scenario_running = False
            return

        self.get_logger().info('Navigation reached target location.')

        goal_marker_msg = Int32()
        goal_marker_msg.data = goal_marker_id

        self.parking_event.clear()
        self.target_marker_pub.publish(goal_marker_msg)

        if not self.parking_event.wait(timeout=90.0):
                    self.get_logger().error('Parking did not complete within timeout.')
                    self.scenario_running = False
                    return

        place_msg = String()
        place_msg.data = f'place_target:{object_name}'
        self.manipulator_event.clear()
        self.manipulator_pub.publish(place_msg)

        if not self.manipulator_event.wait(timeout=30.0):
            self.get_logger().error('Manipulator place_target did not complete within timeout.')
            self.scenario_running = False
            return
        self.get_logger().info('Manipulator place_target completed.')
        self.get_logger().info('Returning to origin.')

        try:
            self.navigate( [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0])
        except Exception as e:
            self.get_logger().error(f'Return failed: {e}')
            return
        
        self.get_logger().info('Origin reached.')
        self.get_logger().info('Scenario completed.')
        self.scenario_running = False


    def run_scenario2(self):

        self.scenario_running = True
        motion_started = False
        completed = False
        parking_started = False

        # Nav2 이동 함수
        
        try:

                        # 1. YAML 파라미터 불러오기

            prefix = f'scenario.{self.selected_scenario}.'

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

            future = self.yolo_param_client.call_async(req)

            deadline = time.monotonic() + 5.0

            while not future.done():

                if (
                    not rclpy.ok()
                    or time.monotonic() >= deadline
                ):
                    raise RuntimeError('YOLO parameter timeout')

                time.sleep(0.1)

            response = future.result()

            if (
                len(response.results) != 1
                or not response.results[0].successful
            ):
                raise RuntimeError('Target class setting failed')

            self.get_logger().info(
                f'Target: {self.target_class}, Model: {object_name}'
            )

            # 2. 초기 자세 설정

            self.get_logger().info('Setting initial pose.')

            if not self.set_initial_pose():
                raise RuntimeError('Initial pose failed')

            # 3. Goal Pose 이동

            self.get_logger().info(
                f'Moving to goal pose: {goal_pose_list}'
            )

            motion_started = True

            self.navigate(goal_pose_list)

            motion_started = False

            self.get_logger().info('Goal pose reached.')

            # 4. Virtual Marker 상태 확인

            if not self.virtual_param_client.wait_for_service(
                timeout_sec=5.0
            ):
                raise RuntimeError(
                    'Virtual Marker unavailable'
                )

            req = GetParameters.Request()

            req.names = [
                'test_mode',
                'offset_calibrated',
                'marker_id'
            ]

            future = self.virtual_param_client.call_async(req)

            deadline = time.monotonic() + 5.0

            while not future.done():

                if (
                    not rclpy.ok()
                    or time.monotonic() >= deadline
                ):
                    raise RuntimeError(
                        'Parameter service timeout'
                    )

                time.sleep(0.1)

            response = future.result()

            if (
                response.values[0].bool_value
                or not response.values[1].bool_value
            ):
                raise RuntimeError(
                    'Virtual Marker calibration required'
                )

            if response.values[2].integer_value != target_marker_id:
                raise RuntimeError(
                    'Virtual Marker ID mismatch'
                )

                        # 5. Virtual Marker 최초 인식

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

            self.target_marker_pub.publish(marker_msg)

            if not self.parking_event.wait(timeout=90.0):
                raise RuntimeError(
                    'Pick parking timeout'
                )

            parking_started = False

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

            # 8. End Pose 이동

            self.get_logger().info(
                'Moving to end pose.'
            )

            self.navigate(end_pose_list)

            self.get_logger().info(
                'End pose reached.'
            )

            # 9. Place ArUco Parking

            goal_marker_msg = Int32()
            goal_marker_msg.data = goal_marker_id

            self.parking_event.clear()

            parking_started = True

            self.target_marker_pub.publish(
                goal_marker_msg
            )

            if not self.parking_event.wait(timeout=90.0):
                raise RuntimeError(
                    'Place parking timeout'
                )

            parking_started = False

            self.get_logger().info(
                'Place parking completed.'
            )

            # 10. Place

            place_msg = String()
            place_msg.data = f'place_target:{object_name}'

            self.manipulator_event.clear()

            self.manipulator_pub.publish(place_msg)

            if not self.manipulator_event.wait(timeout=30.0):
                raise RuntimeError('Place timeout')

            self.get_logger().info(
                'Place completed.'
            )
            
            self.get_logger().info('Returning to origin.')       
            self.navigate( [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0])
            self.get_logger().info('Origin reached.')

            # 11. 시나리오 종료

            completed = True

            self.get_logger().info(
                'Scenario 2 completed.'
            )

        except Exception as e:

            self.get_logger().error(
                f'Scenario 2 failed: {e}'
            )

        finally:

            if parking_started:

                self.target_marker_pub.publish(
                    Int32(data=-1)
                )

            self.virtual_select_pub.publish(
                Int32(data=-1)
            )

            self.scenario_running = (
                motion_started and not completed
            )
            if self.scenario_running:
                self.get_logger().warn(
                    'Scenario locked: check robot state'
                )
            else:
                self.get_logger().info('Ready for next LLM command.')


def main(args=None):
    rclpy.init(args=args)
    node = Core()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
