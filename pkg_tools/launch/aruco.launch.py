from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():

    marker_size_arg = DeclareLaunchArgument(
        'marker_size',
        default_value='0.025',
        description='marker size double value')
    marker_size = LaunchConfiguration('marker_size')
    enabled_arg = DeclareLaunchArgument('tracker_enabled', default_value='true')

    tracker_node = Node(
        package='my_first_pkg',
        executable='aruco_tracker',
        name='aruco_tracker',
        output='screen',
        parameters=[{
            'marker_size': marker_size,
            'enabled': ParameterValue(LaunchConfiguration('tracker_enabled'), value_type=bool)
        }],
    )

    parking_node = Node(
        package='my_first_pkg',
        executable='aruco_parking',
        name='aruco_parking',
        output='screen',
    )

    return LaunchDescription([
        marker_size_arg,
        enabled_arg,
        tracker_node,
        parking_node,
    ])
