import do_mpc
import numpy as np
from casadi import *
from casadi.tools import *
import sys

from . import globals

sys.path.append("../../")


class MPC:
    def __init__(self, vehicle):
        self.vehicle = vehicle
        self.model = vehicle.model

        self.horizon = 15
        globals.horizon = self.horizon

        self.mpc_Ts = self.vehicle.Ts  # 0.08

        self.current_prediction = None

        self.mpc = do_mpc.controller.MPC(self.model)

        self.current_vel = 0.0

        # disable to output!
        nlpsol_opts = {
            "ipopt.print_level": 0,
            "print_time": 0,
            "ipopt.max_iter": 30,  # borderline for convergence, but can be increased if needed
            "ipopt.tol": 1e-4,  # tolerance for convergence -> lower tolerance means more accurate solution but slower convergence
            "ipopt.warm_start_init_point": "yes",  # warm start the optimization with the previous solution
        }

        self.mpc.set_param(nlpsol_opts=nlpsol_opts)

        setup_mpc = {
            "n_robust": 0,
            "n_horizon": self.horizon,
            "t_step": self.mpc_Ts,
            # "state_discretization": "collocation",
            "store_full_solution": False,
        }
        self.mpc.set_param(**setup_mpc)

        # define the objective function and constriants
        self.objective_function_setup()
        self.constraints_setup()

        # provide time-varing parameters: setpoints/references
        self.tvp_template = self.mpc.get_tvp_template()
        self.mpc.set_tvp_fun(self.tvp_fun)

        self.mpc.setup()

    def tvp_fun(self, t_now):
        path_resolution = 0.01

        v_plan = self.vehicle.current_waypoint.v_ref
        if v_plan is None:
            v_plan = 0.5

        acc_max = 0.5  # same as the upper acc bound in constraints_setup
        v_k = min(self.current_vel, v_plan)  # start from the measured speed
        distance_ahead = 0.0

        for k in range(self.horizon + 1):
            # distance the car can really cover until step k -> waypoint index
            waypoint_offset = int(round(distance_ahead / path_resolution))

            current_waypoint = self.vehicle.reference_path.get_waypoint(
                self.vehicle.wp_id + waypoint_offset
            )

            self.tvp_template["_tvp", k, "x_ref"] = current_waypoint.x
            self.tvp_template["_tvp", k, "y_ref"] = current_waypoint.y
            self.tvp_template["_tvp", k, "psi_ref"] = current_waypoint.psi
            self.tvp_template["_tvp", k, "vel_ref"] = (
                current_waypoint.v_ref if current_waypoint.v_ref is not None else v_plan
            )

            # advance one step: drive with v_k, then speed up towards v_plan
            distance_ahead += v_k * self.mpc_Ts
            v_k = min(v_k + acc_max * self.mpc_Ts, v_plan)

        return self.tvp_template

    def constraints_setup(self, vel_bound=[0.1, 1.0], reset=False):

        # states constraints
        self.mpc.bounds["lower", "_x", "pos_x"] = -np.inf
        self.mpc.bounds["upper", "_x", "pos_x"] = np.inf
        self.mpc.bounds["lower", "_x", "pos_y"] = -np.inf
        self.mpc.bounds["upper", "_x", "pos_y"] = np.inf
        self.mpc.bounds["lower", "_x", "psi"] = -2 * np.pi
        self.mpc.bounds["upper", "_x", "psi"] = 2 * np.pi
        self.mpc.bounds["lower", "_x", "vel"] = vel_bound[0]
        self.mpc.bounds["upper", "_x", "vel"] = vel_bound[1]
        # self.mpc.bounds["lower", "_x", "e_y"] = -1.0
        # self.mpc.bounds["upper", "_x", "e_y"] = 1.0

        # input constraints
        self.mpc.bounds["lower", "_u", "acc"] = -0.5
        self.mpc.bounds["upper", "_u", "acc"] = 0.5
        self.mpc.bounds["lower", "_u", "delta"] = -0.26
        self.mpc.bounds["upper", "_u", "delta"] = 0.26

        if reset is True:
            self.mpc.setup()

    def update_new_bound(self, ay_max=4.0):
        # Compute dynamic constraints on e_y
        ey_ub, ey_lb, _ = self.vehicle.reference_path.update_path_constraints(
            self.vehicle.wp_id + 1,
            self.horizon,
            2 * self.vehicle.safety_margin,
            self.vehicle.safety_margin,
        )

        # Get curvature predictions from previous control signals
        kappa_pred = 0
        # np.tan(np.array(self.mpc.data['_u', 'delta'][0])) / self.vehicle.length

        # Constrain maximum speed based on predicted car curvature
        vel_ub = np.sqrt(ay_max / (np.abs(kappa_pred) + 1e-12))

        return ey_ub, ey_lb, vel_ub

    def get_control(self, x0):

        # update current waypoint
        self.vehicle.get_current_waypoint()

        current_x = self.vehicle.current_waypoint.x
        current_y = self.vehicle.current_waypoint.y
        # print(f"current waypoint x", self.vehicle.current_waypoint.x)
        # print(f"current waypoint x", self.vehicle.current_waypoint.y)

        self.current_vel = float(x0[3])  # current velocity

        # solve optization problem
        u0 = self.mpc.make_step(x0)
        self.mpc.reset_history()

        return np.array([u0[0], u0[1]]), current_x, current_y

    def distance_update(self, states, time_diff_s):
        vel, psi = states[3], states[2]

        s_dot = vel * np.cos(self.mpc.data["_aux", "psi_diff"][0])

        globals.s += s_dot * time_diff_s

    def objective_function_setup(self):
        lterm = (
            self.model.aux["psi_diff"] ** 2
            + (self.model.x["pos_x"] - self.model.tvp["x_ref"]) ** 2
            + (self.model.x["pos_y"] - self.model.tvp["y_ref"]) ** 2
        )
        mterm = (
            (self.model.x["pos_x"] - self.model.tvp["x_ref"]) ** 2
            + (self.model.x["pos_y"] - self.model.tvp["y_ref"]) ** 2
            + 0.1 * (self.model.x["vel"] - self.model.tvp["vel_ref"]) ** 2
        )

        self.mpc.set_objective(mterm=mterm, lterm=lterm)
        self.mpc.set_rterm(
            acc=0.01, delta=0.75
        )  # acc and delta are the control inputs, and we want to penalize large changes in these inputs to ensure smooth control actions.
