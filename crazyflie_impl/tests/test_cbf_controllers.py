"""Offline equations, numerical optimization, sampled closed-loop and API tests."""

import math
import unittest
import random

from switching_cbf_qp.cbf_filters import (
    linear_barriers,
    DIAMOND_CENTER,
    DIAMOND_RADIUS,
    LinearBarrier,
    SwitchingCBFFilter,
    ComposedCBFFilter,
    BNCBFFilter,
)
from switching_cbf_qp.nominal_controllers import PGoalController, PIGoalController
from switching_cbf_qp.single_integrator_controller import (
    VxVyCommander,
    example_commander,
)
from utils.velocity_projection import (
    CBFDomainError,
    CBFInfeasibleError,
    _project_velocity,
)


class BarrierTests(unittest.TestCase):
    def test_translated_diamond_geometry_and_fresh_immutable_collection(self):
        barriers = linear_barriers()
        self.assertEqual(DIAMOND_CENTER, (0, 2))
        self.assertEqual(DIAMOND_RADIUS, 1)
        self.assertEqual(tuple(b.value((2, 4)) for b in barriers), (-1, 3, -1, -5))
        self.assertIsNot(barriers, linear_barriers())
        for point in (
            (0, 0),
            (0, 5),
            (0, 2),
            (0, 1),
            (0, 3),
            (-1, 2),
            (1, 2),
            (0.2, 2.1),
        ):
            expected = abs(point[0]) + abs(point[1] - 2) - 1
            self.assertAlmostEqual(max(b.value(point) for b in barriers), expected)
        self.assertGreater(max(b.value((0, 0)) for b in barriers), 0)
        self.assertGreater(max(b.value((0, 5)) for b in barriers), 0)
        self.assertLess(max(b.value((0, 2)) for b in barriers), 0)
        with self.assertRaises(ValueError):
            LinearBarrier((0, 0), 1)


class NominalTests(unittest.TestCase):
    def test_factory_selects_p_or_pi_without_cbf_and_uses_speed_disk(self):
        for name in (None, "None"):
            for nominal in (PGoalController, PIGoalController):
                commander = example_commander(name, nominal_controller=nominal)
                self.assertIsNone(commander.cbf_filter)
                self.assertIs(type(commander.nominal_controller), nominal)
                velocity = commander.command(-4, -2, dt=0.02, now=0)
                self.assertAlmostEqual(math.hypot(*velocity), 0.5)
                self.assertGreater(velocity[1], velocity[0])
                self.assertGreater(velocity[1], 0)
        configured = PIGoalController(kp=0.3, ki=0.2)
        commander = example_commander(
            None, nominal_controller=configured, position_resolution=0.1
        )
        self.assertIs(commander.nominal_controller, configured)
        commander.command(4.123, 0.234, dt=0.02, now=0)
        self.assertAlmostEqual(commander.last_position[0], 4.1)
        self.assertAlmostEqual(commander.last_position[1], 0.2)
        with self.assertRaises(ValueError):
            example_commander("swtiching")

    def test_factory_pi_speed_antiwindup_and_independent_state(self):
        first = example_commander(None, nominal_controller=PIGoalController)
        second = example_commander(None, nominal_controller=PIGoalController)
        for step in range(10):
            first.command(-4, 0, dt=0.02, now=step * 0.02)
        self.assertEqual(first.nominal_controller.integral, (0, 0))
        self.assertAlmostEqual(first.command(-0.25, 5, dt=0.02, now=0.2)[0], 0.2505)
        self.assertAlmostEqual(first.nominal_controller.integral[0], 0.005)
        self.assertEqual(second.nominal_controller.integral, (0, 0))
        self.assertIsNot(first.nominal_controller, second.nominal_controller)

    def test_commander_is_the_only_speed_setting_for_every_controller(self):
        for nominal in (PGoalController, PIGoalController):
            for name, policy in (
                (None, 1),
                ("switching", 1),
                ("switching", 2),
                ("composed", 1),
                ("bncbf", 1),
            ):
                with self.subTest(
                    nominal=nominal.__name__, name=name, policy=policy
                ):
                    commander = example_commander(
                        name, policy, nominal_controller=nominal
                    )
                    self.assertEqual(commander.max_speed, 0.5)
                    self.assertFalse(hasattr(commander.cbf_filter, "max_speed"))
                    self.assertFalse(
                        hasattr(commander.cbf_filter, "component_limit")
                    )
                    for radius in (0.5, 0.2):
                        commander.max_speed = radius
                        commander.reset()
                        velocity = commander.command(-4, 1.5, dt=0.02, now=0)
                        self.assertAlmostEqual(math.hypot(*velocity), radius)
        for invalid in (None, 0, -1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                VxVyCommander(max_speed=invalid)
        for kwargs in ({"max_speed": 0.5}, {"component_limit": 1}):
            with self.assertRaises(TypeError):
                BNCBFFilter(**kwargs)

    def test_p_nominal_is_unsaturated_before_filter(self):
        p = PGoalController()
        self.assertEqual(p.command((-4, 0), (4.5, 0)), (8.5, 0))
        commander = VxVyCommander(PGoalController(kp=0.4))
        self.assertEqual(commander.command(0, 0), (0, 0.5))
        self.assertEqual(commander.last_nominal_velocity, (0, 2.0))

    def test_default_class_constructs_independent_nominal_controllers(self):
        first, second = VxVyCommander(), VxVyCommander()
        self.assertIsInstance(first.nominal_controller, PGoalController)
        self.assertIsNot(first.nominal_controller, second.nominal_controller)
        self.assertEqual(first.nominal_controller.kp, PGoalController().kp)
        self.assertFalse(hasattr(first, "kp"))
        pi_first = VxVyCommander(PIGoalController)
        pi_second = VxVyCommander(PIGoalController)
        pi_first.command(0, 4.9, dt=0.1, now=0)
        self.assertNotEqual(pi_first.nominal_controller.integral, (0, 0))
        self.assertEqual(pi_second.nominal_controller.integral, (0, 0))

    def test_nominal_component_required_none_and_wrapper_gains_rejected(self):
        with self.assertRaises(ValueError):
            VxVyCommander(nominal_controller=None)
        with self.assertRaises(TypeError):
            VxVyCommander(kp=0.4)
        configured = PIGoalController(kp=0.3, ki=0.2)
        commander = VxVyCommander(configured)
        self.assertIs(commander.nominal_controller, configured)
        self.assertEqual(configured.kp, 0.3)
        self.assertEqual(configured.ki, 0.2)

    def test_pi_integrates_with_explicit_dt_and_resets(self):
        pi = PIGoalController(kp=0.4, ki=0.2)
        self.assertEqual(pi.command((0, 0), (1, 0), 0.1), (0.42000000000000004, 0))
        pi.feedback((0.42000000000000004, 0))
        self.assertAlmostEqual(pi.integral[0], 0.1)
        self.assertAlmostEqual(pi.command((0, 0), (1, 0), 0.1)[0], 0.44)
        pi.reset()
        self.assertEqual(pi.integral, (0, 0))
        with self.assertRaises(ValueError):
            pi.command((0, 0), (1, 0), 0.5)

    def test_pi_conditional_antiwindup_for_speed_and_cbf_intervention(self):
        for safety_filter, position in ((None, (0, 0)), (BNCBFFilter(), (-1, 2))):
            pi = PIGoalController(kp=1, ki=0.2)
            commander = VxVyCommander(
                goal=(4.5, 2),
                max_speed=0.5,
                nominal_controller=pi,
                cbf_filter=safety_filter,
            )
            for step in range(30):
                commander.command(*position, dt=0.02, now=step * 0.02)
            self.assertEqual(pi.integral, (0, 0))

    def test_pi_rejects_gap_and_goal_change_clears_state(self):
        pi = PIGoalController()
        commander = VxVyCommander(goal=(1, 0), nominal_controller=pi)
        commander.command(0.9, 0, now=0)
        commander.command(0.9, 0, now=0.1)
        self.assertGreater(pi.integral[0], 0)
        with self.assertRaises(ValueError):
            commander.command(0.9, 0, now=1)
        self.assertEqual(pi.integral, (0, 0))
        commander.set_goal(0, 1)
        self.assertIsNone(commander._last_time)

    def test_pi_removes_constant_velocity_bias_in_sampled_model(self):
        final = []
        for nominal in (PGoalController(0.6), PIGoalController(kp=0.6, ki=0.2)):
            commander = VxVyCommander(goal=(1, 0), nominal_controller=nominal)
            x = 0
            for step in range(2000):
                vx, _ = commander.command(x, 0, dt=0.02, now=step * 0.02)
                x += 0.02 * (vx - 0.02)
            final.append(abs(1 - x))
        self.assertGreater(final[0], 0.03)
        self.assertLess(final[1], 0.001)


class ProjectionTests(unittest.TestCase):
    def test_disk_and_halfplane_projection(self):
        radial = _project_velocity((2, -3), 0.5)
        self.assertAlmostEqual(radial[0], 1 / math.sqrt(13))
        self.assertAlmostEqual(radial[1], -1.5 / math.sqrt(13))
        result = _project_velocity((1, 0), 0.5, [((-1, 1), 0)])
        self.assertAlmostEqual(result[0], 0.5 / math.sqrt(2))
        self.assertAlmostEqual(result[1], 0.5 / math.sqrt(2))

    def test_disk_is_joint_constraint_not_post_clip(self):
        result = _project_velocity((1, 1), 0.5, [((1, 0), 0.4)])
        self.assertAlmostEqual(result[0], 0.4)
        self.assertAlmostEqual(result[1], 0.3)
        self.assertAlmostEqual(math.hypot(*result), 0.5)

    def test_infeasible_constraints_raise(self):
        for rows in (
            [((1, 0), 2)],
            [((1, 0), 0.6)],
            [((1, 0), 0.2), ((-1, 0), -0.1)],
        ):
            with self.assertRaises(CBFInfeasibleError):
                _project_velocity((0, 0), 0.5, rows)

    def test_random_projections_match_independent_scipy_optimizer(self):
        try:
            from scipy.optimize import minimize
        except ImportError:
            self.skipTest(
                "SciPy is only needed for independent numerical cross-check"
            )
        rng = random.Random(314)
        for trial in range(40):
            radius = 0.3 if trial % 2 else 0.5
            # All these halfplanes contain 0, so feasibility is independently known.
            rows = [
                ((math.cos(a), math.sin(a)), -rng.uniform(0.05, 0.6))
                for a in (rng.uniform(0, 6.28) for _ in range(4))
            ]
            target = (rng.uniform(-2, 2), rng.uniform(-2, 2))
            exact = _project_velocity(target, radius, rows)
            constraints = [
                {
                    "type": "ineq",
                    "fun": lambda u, a=a, b=b: a[0] * u[0] + a[1] * u[1] - b,
                    "jac": lambda u, a=a: a,
                }
                for a, b in rows
            ]
            constraints.append(
                {
                    "type": "ineq",
                    "fun": lambda u: radius**2 - u[0] ** 2 - u[1] ** 2,
                    "jac": lambda u: (-2 * u[0], -2 * u[1]),
                }
            )
            numeric = minimize(
                lambda u: 0.5 * sum((a - b) ** 2 for a, b in zip(u, target)),
                (0.0, 0.0),
                jac=lambda u: (u[0] - target[0], u[1] - target[1]),
                constraints=constraints,
                method="SLSQP",
                options={"ftol": 1e-9, "maxiter": 100},
            )
            self.assertTrue(numeric.success, numeric.message)
            self.assertLess(math.dist(exact, numeric.x), 2e-5)


class FilterTests(unittest.TestCase):
    def test_policy_i_margin_trigger_and_smallest_candidate(self):
        control = SwitchingCBFFilter(
            policy=1,
            initial_index=0,
            eta_low=math.sqrt(0.5) + 0.01,
            eta_high=math.sqrt(0.5) + 0.05,
        )
        control.reset((-4, 1), now=0)
        position = (0.0275, 3.0325)  # h1=.005, h2=.06 for these explicit margins.
        result = control.filter(position, (1, 0), now=0.1, max_speed=0.5)
        self.assertEqual(control.active_index, 1)
        self.assertEqual(control.switch_count, 1)
        self.assertEqual(control.switch_history, [(0.1, 0, 1)])
        h = control.barriers[1].value(position)
        self.assertGreaterEqual(
            sum(a * u for a, u in zip(control.barriers[1].normal, result)) + h, -1e-9
        )

    def test_policy_i_interior_existence_is_strict(self):
        control = SwitchingCBFFilter(
            policy=1,
            initial_index=0,
            eta_low=math.sqrt(0.5) + 0.01,
            eta_high=math.sqrt(0.5) + 0.05,
        )
        control.reset((-4, 1), now=0)
        control.filter(
            (0.0225, 3.0275), (1, 0), now=0.1, max_speed=0.5
        )  # candidate sup exactly support + .05
        self.assertEqual(control.active_index, 0)

    def test_policy_i_small_threshold_does_not_silently_use_policy_ii(self):
        control = SwitchingCBFFilter(
            policy=1, eta_low=0.05, eta_high=0.15, initial_index=0
        )
        control.reset((-4, 1), now=0)
        control.filter((0.175, 3.225), (1, 0), now=0.1, max_speed=0.5)
        self.assertEqual(
            control.active_index, 0
        )  # disk support exceeds eta_low, hence no trigger

    def test_policy_ii_thresholds_and_initial_hold(self):
        control = SwitchingCBFFilter(policy=2, initial_index=0, initial_hold=0.02)
        position = (0.1, 3.14)  # h1=.04, h2=.24
        control.filter(position, (1, 0), now=0, max_speed=0.5)
        self.assertEqual(control.active_index, 0)
        control.filter(position, (1, 0), now=0.01, max_speed=0.5)
        self.assertEqual(control.active_index, 0)
        control.filter(position, (1, 0), now=0.03, max_speed=0.5)
        self.assertEqual(control.active_index, 1)
        control.reset()
        self.assertIsNone(control.active_index)
        self.assertFalse(control.switch_history)

    def test_policy_uses_actual_disk_support(self):
        control = SwitchingCBFFilter()
        self.assertAlmostEqual(control._support((-1, 1), 0.2), 0.2 * math.sqrt(2))
        self.assertAlmostEqual(control._support((-1, 1), 0.5), math.sqrt(0.5))

    def test_switching_policies_continue_after_feasible_negative_barrier(self):
        for policy in (1, 2):
            with self.subTest(policy=policy):
                control = SwitchingCBFFilter(policy=policy)
                control.reset((0, 0), now=0)
                point = (0.39793816208839417, 1.4091458320617676)
                for step in range(50):
                    velocity = control.filter(
                        point, (-0.16, 1.44), max_speed=0.5, now=(step + 1) * 0.02
                    )
                    h = control.barriers[2].value(point)
                    derivative = velocity[0] - velocity[1]
                    self.assertLess(h, 0)
                    self.assertGreater(derivative, 0)
                    self.assertGreaterEqual(derivative + control.alpha * h, -1e-9)
                    self.assertLessEqual(math.hypot(*velocity), 0.5 + 1e-9)
                    self.assertEqual(control.active_index, 2)
                    self.assertEqual(control.switch_count, 0)
                    self.assertTrue(
                        control.last_diagnostics["outside_active_region"]
                    )
                    self.assertAlmostEqual(
                        control.last_diagnostics["cbf_residual"], derivative + h
                    )
                    next_point = tuple(p + 0.02 * v for p, v in zip(point, velocity))
                    self.assertGreater(control.barriers[2].value(next_point), h)
                    point = next_point

    def test_negative_active_barrier_can_switch_to_an_eligible_safe_region(self):
        for policy in (1, 2):
            control = SwitchingCBFFilter(policy=policy, initial_index=2)
            control.reset((0, 0), now=0)
            # h3=-.1 and h2=.5: active region crossed, another region is safe.
            control.filter((1.2, 2.3), (-1, 1), max_speed=0.5, now=0.1)
            self.assertEqual(control.active_index, 1)
            self.assertEqual(control.switch_count, 1)
            self.assertFalse(control.last_diagnostics["outside_active_region"])

    def test_negative_barrier_only_raises_when_the_speed_disk_is_infeasible(self):
        for policy in (1, 2):
            control = SwitchingCBFFilter(policy=policy)
            control.reset((0, 0), now=0)
            with self.assertRaises(CBFInfeasibleError):
                control.filter((0, 2), (0, 1), max_speed=0.5, now=0.1)
            # The filter retains its selection, and never substitutes nominal input.
            self.assertEqual(control.active_index, 2)
            self.assertEqual(control.switch_count, 0)

    def test_bncbf_exact_ties_preserved_without_tolerance_expansion(self):
        control = BNCBFFilter()
        result = control.filter((-1, 2), (1, 0), max_speed=0.5)
        self.assertLess(math.hypot(*result), 1e-9)
        self.assertEqual(control.last_diagnostics["active_indices"], (0, 3))
        result = control.filter((-1, 2 + 1e-5), (1, 0), max_speed=0.5)
        self.assertEqual(control.last_diagnostics["active_indices"], (0,))
        self.assertGreater(result[1], 0.35)

    def test_composition_stable_evaluation_and_gradient(self):
        control = ComposedCBFFilter()
        value, gradient = control.value_and_gradient((-2, 2))
        self.assertAlmostEqual(value, 1 - math.log(2) / 5)
        self.assertAlmostEqual(gradient[0], -1)
        self.assertAlmostEqual(gradient[1], 0)
        value, gradient = control.value_and_gradient((1000, 1000))
        self.assertTrue(math.isfinite(value))
        self.assertTrue(all(math.isfinite(v) for v in gradient))
        position = (3, 1)
        _, gradient = control.value_and_gradient(position)
        for axis in range(2):
            plus, minus = list(position), list(position)
            plus[axis] += 1e-6
            minus[axis] -= 1e-6
            derivative = (
                control.value_and_gradient(plus)[0]
                - control.value_and_gradient(minus)[0]
            ) / 2e-6
            self.assertAlmostEqual(gradient[axis], derivative, places=6)

    def test_all_filters_accept_mocap_origin_and_new_goal(self):
        for name, policy in (
            ("switching", 1),
            ("switching", 2),
            ("composed", 1),
            ("bncbf", 1),
        ):
            for point in ((0, 0), (0, 5)):
                with self.subTest(name=name, policy=policy, point=point):
                    commander = example_commander(name, policy)
                    self.assertEqual(commander.goal, (0, 5))
                    velocity = commander.command(*point, dt=0.02, now=0)
                    self.assertLessEqual(math.hypot(*velocity), 0.5 + 1e-9)
                    if point == (0, 5):
                        self.assertEqual(velocity, (0, 0))

    def test_switching_initial_domain_and_other_filters_actual_infeasibility(self):
        with self.assertRaises(CBFDomainError):
            SwitchingCBFFilter().filter((0, 2), (1, 0), max_speed=0.5)
        # At the center, composition has zero gradient with negative h;
        # BNCBF has incompatible recovery rows from all four maximizers.
        for control in (ComposedCBFFilter(), BNCBFFilter()):
            with self.subTest(filter=type(control).__name__):
                with self.assertRaises(CBFInfeasibleError):
                    control.filter((0, 2), (1, 0), max_speed=0.5)
        # A small negative composed value also becomes infeasible if its
        # required correction exceeds the commander's speed limit.
        with self.assertRaises(CBFInfeasibleError):
            ComposedCBFFilter().filter((0, 0.9), (0, 1), max_speed=0.01)
        with self.assertRaises(CBFInfeasibleError):
            BNCBFFilter().filter((0, 1.1), (0, 1), max_speed=0.01)

    def test_composed_recorded_rounding_crossing_returns_recovery_velocity(self):
        control = VxVyCommander(
            PGoalController(0.4), ComposedCBFFilter(), position_resolution=0.1
        )
        control.command(0, 0, now=0)
        for step, point in enumerate(
            (
                (-0.030451565980911255, 0.8408664464950562),
                (-0.03072590008378029, 0.8505234718322754),
                (0, 0.91),
                (0, 0.84),
            ),
            start=1,
        ):
            velocity = control.command(*point, now=step * 0.02)
            diagnostics = control.cbf_filter.last_diagnostics
            h, gradient = control.cbf_filter.value_and_gradient(
                control.last_position
            )
            residual = sum(a * v for a, v in zip(gradient, velocity)) + h
            self.assertGreaterEqual(residual, -1e-9)
            self.assertLessEqual(math.hypot(*velocity), 0.5 + 1e-9)
            self.assertAlmostEqual(diagnostics["cbf_residual"], residual)
            self.assertEqual(diagnostics["outside_active_region"], h < 0)
            if h < 0:
                self.assertLess(velocity[1], 0)
                self.assertAlmostEqual(velocity[1], -0.03862738606426444)

    def test_composed_recovers_outside_its_conservative_boundary(self):
        control = ComposedCBFFilter()
        position = (
            -1,
            2,
        )  # On the diamond, but inside the composed exclusion region.
        for step in range(50):
            h, gradient = control.value_and_gradient(position)
            self.assertLess(h, 0)
            velocity = control.filter(position, (1, 0), max_speed=0.5)
            derivative = sum(a * v for a, v in zip(gradient, velocity))
            self.assertGreater(derivative, 0)
            self.assertGreaterEqual(derivative + h, -1e-9)
            self.assertLessEqual(math.hypot(*velocity), 0.5 + 1e-9)
            next_position = tuple(p + 0.02 * v for p, v in zip(position, velocity))
            self.assertGreater(control.value_and_gradient(next_position)[0], h)
            position = next_position

    def test_bncbf_recovers_with_negative_single_and_tied_maximizers(self):
        for point, expected_active in (((0.4, 1.42), (2,)), ((0, 1.02), (2, 3))):
            with self.subTest(point=point):
                control = BNCBFFilter()
                for step in range(50):
                    values = control._values(point)
                    velocity = control.filter(point, (0, 1), max_speed=0.5)
                    diagnostics = control.last_diagnostics
                    self.assertLess(max(values), 0)
                    self.assertTrue(diagnostics["outside_active_region"])
                    self.assertEqual(diagnostics["active_indices"], expected_active)
                    residuals = []
                    for i in expected_active:
                        derivative = sum(
                            a * v
                            for a, v in zip(control.barriers[i].normal, velocity)
                        )
                        self.assertGreater(derivative, 0)
                        residuals.append(derivative + values[i])
                        self.assertGreaterEqual(residuals[-1], -1e-9)
                    self.assertAlmostEqual(
                        diagnostics["cbf_residual"], min(residuals)
                    )
                    self.assertLessEqual(math.hypot(*velocity), 0.5 + 1e-9)
                    next_point = tuple(p + 0.02 * v for p, v in zip(point, velocity))
                    self.assertGreater(max(control._values(next_point)), max(values))
                    point = next_point

    def test_all_filters_satisfy_their_inequalities_and_joint_speed_cap(self):
        position = (-3.5, 0.2)
        for control in (
            SwitchingCBFFilter(policy=1),
            SwitchingCBFFilter(policy=2),
            ComposedCBFFilter(),
            BNCBFFilter(),
        ):
            u = control.filter(position, (2, -1), now=0, max_speed=0.5)
            self.assertLessEqual(math.hypot(*u), 0.5 + 1e-9)
            if isinstance(control, ComposedCBFFilter):
                h, normal = control.value_and_gradient(position)
                self.assertGreaterEqual(
                    sum(a * b for a, b in zip(normal, u)) + h, -1e-9
                )
            else:
                indices = (
                    [control.active_index]
                    if isinstance(control, SwitchingCBFFilter)
                    else control.last_diagnostics["active_indices"]
                )
                for i in indices:
                    barrier = control.barriers[i]
                    self.assertGreaterEqual(
                        sum(a * b for a, b in zip(barrier.normal, u))
                        + barrier.value(position),
                        -1e-9,
                    )

    def test_commander_quantizes_once_before_nominal_and_filter(self):
        control = VxVyCommander(
            PGoalController(kp=1),
            goal=(0, 5),
            position_resolution=0.1,
            cbf_filter=BNCBFFilter(),
        )
        control.command(-1.101, 2.001, now=0)
        self.assertEqual(control.last_position, (-1.1, 2))
        self.assertEqual(
            control.cbf_filter.last_diagnostics["active_indices"], (0, 3)
        )
        self.assertAlmostEqual(control.last_nominal_velocity[0], 1.1)

    def test_sampled_filtered_runs_keep_safety_and_half_meter_speed(self):
        for name, policy in (
            ("switching", 1),
            ("switching", 2),
            ("composed", 1),
            ("bncbf", 1),
        ):
            commander = example_commander(name, policy=policy)
            position = [0, 0]
            for step in range(4000):
                u = commander.command(*position, dt=0.01, now=step * 0.01)
                self.assertLessEqual(math.hypot(*u), 0.5 + 1e-9)
                position = [p + 0.01 * v for p, v in zip(position, u)]
                self.assertGreaterEqual(
                    max(b.value(position) for b in linear_barriers()), -1e-8
                )
            if name == "switching":
                self.assertLess(math.dist(position, (0, 5)), 0.02)
                self.assertGreater(commander.cbf_filter.switch_count, 0)

    def test_invalid_configuration(self):
        for factory in (
            lambda: SwitchingCBFFilter(policy=3),
            lambda: SwitchingCBFFilter(eta_low=0.2, eta_high=0.1),
            lambda: SwitchingCBFFilter(initial_index=4),
            lambda: ComposedCBFFilter(smoothing=0),
            lambda: BNCBFFilter(tie_tolerance=-1),
        ):
            with self.assertRaises(ValueError):
                factory()


if __name__ == "__main__":
    unittest.main()
