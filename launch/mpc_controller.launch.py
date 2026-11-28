from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    # true in the simulation (clock from Isaac Sim via /clock), false on the real car
    use_sim_time_arg = DeclareLaunchArgument(
        "use_sim_time",
        default_value="false",
        description="Use the simulation clock (/clock) instead of the system clock",
    )
    use_sim_time = LaunchConfiguration("use_sim_time")

    mpc_node = Node(
        package="mpc_controller",
        executable="mpc_node",
        name="mpc_node",
        output="screen",
        parameters=[{"use_sim_time": use_sim_time}],
    )

    return LaunchDescription([use_sim_time_arg, mpc_node])
