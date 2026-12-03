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
        self.virtual_status_pub = self.create_publisher(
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

        self.virtual_params_client = self.create_client(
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

        self.selected_scenario = msg.data.strip()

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

        thread = threading.Thread(target=target)
        thread.start()
        
    def set_initial_pose(self):
        if not self.initial_pose_client.wait_for_service(timeout_sec=5.0):
            self.get_logger().error('Initial pose service not available')
            return False
        future = self.initial_pose_client.call_async(Trigger.Request())
        while not future.done():
            time.sleep(0.1)
        return future.result().success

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
        marker_msg = Int32()
        marker_msg.data = target_marker_id

        self.parking_event.clear()
        self.target_marker_pub.publish(marker_msg)

        if not self.parking_event.wait(timeout=90.0):
            self.get_logger().error('Pick parking timeout.')
            self.scenario_running = False
            return

        # 4. Pick
        pick_msg = String()
        pick_msg.data = f'pick_target:{object_name}'

        self.manipulator_event.clear()
        self.manipulator_pub.publish(pick_msg)

        if not self.manipulator_event.wait(timeout=30.0):
            self.get_logger().error('Pick timeout.')
            self.scenario_running = False
            return

        self.get_logger().info('Pick completed.')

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
        goal_marker_msg = Int32()
        goal_marker_msg.data = goal_marker_id

        self.parking_event.clear()
        self.target_marker_pub.publish(goal_marker_msg)

        if not self.parking_event.wait(timeout=90.0):
            self.get_logger().error('Place parking timeout.')
            self.scenario_running = False
            return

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

        self.get_logger().info('Scenario 2 selected.')

        # 추후 Scenario 2 실행 코드 추가

        self.scenario_running = False

def main(args=None):
    rclpy.init(args=args)
    node = Core()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
