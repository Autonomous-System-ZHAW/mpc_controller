import do_mpc
import numpy as np
from casadi import *
from casadi.tools import *
import sys

from mpc_controller.reference_path import ReferencePath
from . import globals

sys.path.append("../../")


class simple_bycicle_model:
    def __init__(self, reference_path, length, width, Ts):

        # car paramters
        self.length = length
        self.width = width

        # reference and safety
        self.safety_margin = self._compute_safety_margin()
        self.reference_path = reference_path

        # waypoint
        self.wp_id = 0
        self.current_waypoint = self.reference_path.waypoints[self.wp_id]

        # model
        self.Ts = Ts

    def model_setup(self):

        model_type = "discrete"  # either 'discrete' or 'continuous'
        self.model = do_mpc.model.Model(model_type)

        # States struct (optimization variables):
        pos_x = self.model.set_variable(var_type="_x", var_name="pos_x")
        pos_y = self.model.set_variable(var_type="_x", var_name="pos_y")
        psi = self.model.set_variable(var_type="_x", var_name="psi")
        vel = self.model.set_variable(var_type="_x", var_name="vel")
        # lateral (orthogonal) distance from vehicle position to reference path
        # e_y = self.model.set_variable(var_type="_x", var_name="e_y")

        # Input struct (optimization variables):
        acc = self.model.set_variable(var_type="_u", var_name="acc")
        delta = self.model.set_variable(var_type="_u", var_name="delta")

        # reference data
        # using time-varing parameters data type
        x_ref = self.model.set_variable(var_type="_tvp", var_name="x_ref")
        y_ref = self.model.set_variable(var_type="_tvp", var_name="y_ref")
        psi_ref = self.model.set_variable(var_type="_tvp", var_name="psi_ref")
        vel_ref = self.model.set_variable(var_type="_tvp", var_name="vel_ref")
        # lower bound
        ey_lb = self.model.set_variable(var_type="_tvp", var_name="ey_lb")
        # upper bound
        ey_ub = self.model.set_variable(var_type="_tvp", var_name="ey_ub")

        # tracking errors (optimization variables):
        # atan2(sin, cos) wraps the difference to [-pi, pi] in both directions
        psi_diff = atan2(sin(psi - psi_ref), cos(psi - psi_ref))
        # introduce expression psi difference for monitoring
        self.model.set_expression("psi_diff", psi_diff)

        self.model.set_rhs("pos_x", pos_x + self.Ts * vel * np.cos(psi))
        self.model.set_rhs("pos_y", pos_y + self.Ts * vel * np.sin(psi))
        self.model.set_rhs("psi", psi + self.Ts * vel * np.sin(delta) / self.length)
        self.model.set_rhs("vel", vel + self.Ts * acc)
        # going with exact value: np.sin(delta) instead of just delta
        # self.model.set_rhs("psi", vel * np.sin(delta) / self.length)
        # self.model.set_rhs("vel", acc)
        # same as top but with the diff of psi
        # self.model.set_rhs("e_y", vel * np.sin(psi_diff))

        self.model.setup()

    def _compute_safety_margin(self):
        return self.width / np.sqrt(2)

    def get_current_waypoint(self):
        # arc length of each waypoint, starting with 0.0 for waypoint 0
        sum_length = np.concatenate(
            ([0.0], np.cumsum(self.reference_path.segment_lengths))
        )

        # first waypoint whose arc length is greater than s
        next_wp_id = int(np.searchsorted(sum_length, globals.s, side="right"))

        # end of the lap: stay on the last waypoint instead of running out of the array
        if next_wp_id >= len(sum_length):
            next_wp_id = len(sum_length) - 1
        prev_wp_id = max(next_wp_id - 1, 0)

        s_next = sum_length[next_wp_id]
        s_prev = sum_length[prev_wp_id]

        if np.abs(globals.s - s_next) < np.abs(globals.s - s_prev):
            self.wp_id = next_wp_id
        else:
            self.wp_id = prev_wp_id
        self.current_waypoint = self.reference_path.waypoints[self.wp_id]
