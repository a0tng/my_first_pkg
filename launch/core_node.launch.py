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
from launch_ros.substitutions import FindPackageShare
from launch.substitutions import PythonExpression


def generate_launch_description():
    launch_mode_arg = DeclareLaunchArgument(
        'launch_mode',
        default_value='simulation',
        description='launch mode type [simulation, actual]'
    )
    launch_mode = LaunchConfiguration('launch_mode')

    use_sim = PythonExpression(['"', launch_mode, '" == "simulation"'])

    marker_size_arg = DeclareLaunchArgument(
        'marker_size',
        default_value='0.088',
        description='marker size double value'
    )

    ai_python_arg = DeclareLaunchArgument(
        'ai_python',
        default_value=os.path.expanduser('~/miniconda3/envs/ire_ai/bin/python'),
        description='AI Python executable'
    )
    ai_python = LaunchConfiguration('ai_python')

    scenario2_arg = DeclareLaunchArgument(
        'enable_scenario2',
        default_value='true',
    )

    enable_scenario2 = LaunchConfiguration('enable_scenario2')

    marker_size = LaunchConfiguration('marker_size')

    scenario_yaml = PathJoinSubstitution([
        FindPackageShare('my_first_pkg'),
        'config',
        'scenario.yaml'
    ])

    launch_initial_pose = Node(
        package='my_first_pkg',
        executable='go_to_pose',
        output='screen',
        parameters=[{'use_sim_time': True}],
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
            'launch_mode': launch_mode,
            'marker_size': marker_size,
        }.items(),
    )

    launch_gazebo = IncludeLaunchDescription(
        PythonLaunchDescriptionSource([
            PathJoinSubstitution([
                FindPackageShare('my_first_pkg'),
                'pkg_tools',
                'launch',
                'moveit_gazebo.launch.py'
            ])
        ]),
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
            'use_sim': use_sim,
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
        arguments=['--sim', '--serve',],
        output='screen',
        parameters=[{'use_sim_time': True}],
    )
    core_node = Node(
            package='my_first_pkg',
            executable='core',
            name='core',
            output='screen',
            parameters=[
                scenario_yaml,
                {'use_sim_time': True},
            ]
        )

    launch_llm = Node(
        package='my_first_pkg',
        executable='llm_cmd',
        prefix='gnome-terminal --wait --',
        output='screen',
        parameters=[{'use_sim_time': True}],
    )

    launch_yolo_sam = ExecuteProcess(
        cmd=[
            ai_python,
            '-m',
            'my_first_pkg.yolo_cam_detect',
            '--ros-args',
            '-p', 'image_topic:=/pi_camera/image_raw/compressed',
            '-p', 'target_class:=cup',
            '-p', 'use_sim_time:=true',
        ],
        condition=IfCondition(enable_scenario2),
        output='screen',
    )

    launch_virtual_marker = Node(
        package='my_first_pkg',
        executable='virtual_marker',
        parameters=[{
            'camera_info_topic': '/pi_camera/camera_info',
            'camera_frame': 'camera_rgb_frame',
            'marker_id': 200,
            'test_mode': False,
            'offset_calibrated': True,
            'plane_offset': 0.0,
            'use_sim_time': True,
        }],
        condition=IfCondition(enable_scenario2),
        output='screen',
    )

    return LaunchDescription([
        launch_mode_arg,
        marker_size_arg,
        ai_python_arg,
        scenario2_arg,
        launch_initial_pose,
        launch_aruco,
        launch_gazebo,
        launch_nav2,
        launch_manipulator,
        core_node,
        launch_llm,
        launch_yolo_sam,
        launch_virtual_marker,
    ])
