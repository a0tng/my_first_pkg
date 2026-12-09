#sudo timedatectl set-ntp true && sudo systemctl restart systemd-timesyncd
import os
from launch.actions import ExecuteProcess
from launch.conditions import IfCondition

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.actions import IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch.substitutions import PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare

def generate_launch_description():
    marker_size_arg = DeclareLaunchArgument(
        'marker_size',
        default_value='0.025',
        description='marker size double value'
    )
    marker_size = LaunchConfiguration('marker_size')

    ai_python_arg = DeclareLaunchArgument(
        'ai_python',
        default_value=os.path.expanduser('~/miniconda3/envs/ire_ai/bin/python'),
        description='AI Python executable'
    )
    ai_python = LaunchConfiguration('ai_python')

    scenario2_arg = DeclareLaunchArgument(
        'enable_scenario2',
        default_value='false',
    )

    enable_scenario2 = LaunchConfiguration('enable_scenario2')
    virtual_calibrated_arg = DeclareLaunchArgument(
        'virtual_offset_calibrated', default_value='false')
    virtual_plane_arg = DeclareLaunchArgument(
        'virtual_plane_offset', default_value='0.0')

    scenario_yaml = PathJoinSubstitution([
        FindPackageShare('my_first_pkg'),
        'config',
        'scenario.yaml'
    ])

    launch_initial_pose = Node(
        package='my_first_pkg',
        executable='go_to_pose',
        output='screen',
    )

    launch_aruco = IncludeLaunchDescription(
        PythonLaunchDescriptionSource([
            PathJoinSubstitution([
                FindPackageShare('my_first_pkg'),
                'pkg_tools',
                'launch',
                'aruco.launch.py'
            ])
        ]),
        launch_arguments={
            'marker_size': marker_size,
            'tracker_enabled': 'false'
        }.items(),
    )

    launch_nav2 = IncludeLaunchDescription(
        PythonLaunchDescriptionSource([
            PathJoinSubstitution([
                FindPackageShare('my_first_pkg'),
                'pkg_tools',
                'launch',
                'navigation2.launch.py'
            ])
        ]),
        launch_arguments={
            'use_sim': 'false',
            'nav2_start_rviz': 'true',

            'map_yaml_file': PathJoinSubstitution([
                FindPackageShare('my_first_pkg'),
                'pkg_tools',
                'map',
                'map.yaml'
            ]),

            'params_file': PathJoinSubstitution([
                FindPackageShare('my_first_pkg'),
                'pkg_tools',
                'param',
                'turtlebot3_hsc.yaml'
            ])
        }.items(),
    )
    
    launch_manipulator = Node(
        package='my_first_pkg',
        executable='moveit_py_demo',
        arguments=['--serve'],
        output='screen',
    )

    core_node = Node(
            package='my_first_pkg',
            executable='core',
            name='core',
            output='screen',
            parameters=[
                scenario_yaml,
            ]
        )
        
    launch_llm = Node(
        package='my_first_pkg',
        executable='llm_cmd',
        prefix=(
            'env '
            '-u GNOME_TERMINAL_SCREEN '
            '-u GNOME_TERMINAL_SERVICE '
            'gnome-terminal --window --wait --'
        ),
        output='screen',
    )

    launch_yolo_sam = ExecuteProcess(
        cmd=[
            ai_python,
            '-m',
            'my_first_pkg.yolo_cam_detect',
            '--ros-args',
            '-p', 'image_topic:=/camera/image_raw/compressed',
            '-p', 'target_class:=bottle',
            '-p', 'enabled:=false',
        ],
        condition=IfCondition(enable_scenario2),
        output='screen',
    )

    launch_virtual_marker = Node(
        package='my_first_pkg',
        executable='virtual_marker',
        parameters=[{
            'camera_info_topic': '/camera/camera_info',
            'camera_frame': 'camera_rgb_frame',
            'marker_id': 200,
            'test_mode': False,
            'offset_calibrated': ParameterValue(LaunchConfiguration('virtual_offset_calibrated'), value_type=bool),
            'plane_offset': ParameterValue(LaunchConfiguration('virtual_plane_offset'), value_type=float),
            'use_sim_time': False,
        }],
        condition=IfCondition(enable_scenario2),
        output='screen',
    )

    launch_rqt = Node(
        package='rqt_gui',
        executable='rqt_gui',
        arguments=['--perspective-file',PathJoinSubstitution([FindPackageShare('my_first_pkg'), 'robot.perspective']),],
        output='screen'
    )

    return LaunchDescription([
        marker_size_arg,
        ai_python_arg,
        #scenario2_arg,
        #virtual_calibrated_arg,
        #virtual_plane_arg,
        launch_initial_pose,
        launch_aruco,
        launch_nav2,
        launch_manipulator,
        launch_llm,
        #launch_yolo_sam,
        #launch_virtual_marker,
        core_node,
        #launch_rqt,
    ])
