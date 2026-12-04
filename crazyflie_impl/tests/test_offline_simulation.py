from pathlib import Path
import unittest
from unittest.mock import patch
import tempfile
import numpy as np
from switching_cbf_qp import single_integrator_simulation as simulation
from switching_cbf_qp.cbf_filters import linear_barriers
from switching_cbf_qp.nominal_controllers import PGoalController, PIGoalController
from switching_cbf_qp.single_integrator_controller import (
    VxVyCommander,
    example_commander,
)
from switching_cbf_qp.single_integrator_simulation import (
    simulate,
    plot_trajectory,
    DT,
    main,
)


class SimulationTests(unittest.TestCase):
    def test_unfiltered_p_and_pi_euler_commands_and_repeatability(self):
        for nominal, first_vx in (
            (PGoalController, 0.25),
            (PIGoalController, 0.2505),
        ):
            commander = example_commander(None, nominal_controller=nominal)
            first = simulate(commander, start=(-0.25, 5), duration=0.1)
            second = simulate(commander, start=(-0.25, 5), duration=0.1)
            self.assertEqual(first.filter_name, "Unfiltered")
            self.assertAlmostEqual(first.commands[0, 0], first_vx)
            np.testing.assert_array_equal(first.positions, second.positions)
            np.testing.assert_allclose(
                np.diff(first.positions, axis=0), DT * first.commands, atol=1e-15
            )

    def test_cli_allows_p_and_pi_without_cbf(self):
        for nominal, controller in (
            ("p", "PGoalController"),
            ("pi", "PIGoalController"),
        ):
            with (
                self.subTest(nominal=nominal),
                patch.object(simulation, "plot_trajectory") as plot,
                patch("builtins.print"),
            ):
                result = main(
                    ["--none", "--nominal-controller", nominal, "--duration", "0.1"]
                )
                self.assertEqual(result.filter_name, "Unfiltered")
                self.assertEqual(result.nominal_name, controller)
                self.assertEqual(len(result.commands), 5)
                np.testing.assert_allclose(
                    np.linalg.norm(result.commands, axis=1), 0.5
                )
                plot.assert_not_called()

    def test_exact_50hz_euler_alignment_and_no_goal_snapping(self):
        commander = VxVyCommander(PGoalController(kp=0.4), goal=(0.01, 0))
        result = simulate(commander, start=(0, 0), duration=0.1)
        np.testing.assert_allclose(result.times, np.arange(6) * 0.02)
        self.assertEqual(result.positions.shape, (6, 2))
        self.assertEqual(result.commands.shape, (5, 2))
        np.testing.assert_allclose(
            result.positions[1:] - result.positions[:-1],
            DT * result.commands,
            atol=1e-15,
        )
        self.assertAlmostEqual(result.positions[1, 0], 0.00008)
        self.assertLess(result.positions[-1, 0], 0.01)

    def test_repeated_runs_reset_switching_state_and_use_simulated_time(self):
        commander = example_commander("switching", policy=2)
        first = simulate(commander, duration=40)
        second = simulate(commander, duration=40)
        np.testing.assert_array_equal(first.positions, second.positions)
        self.assertLess(first.goal_errors[-1], 0.02)
        self.assertGreater(commander.cbf_filter.switch_count, 0)

    def test_all_filters_and_pi_support_50hz_from_mocap_origin(self):
        for nominal in (PGoalController, PIGoalController):
            for name, policy in [
                ("switching", 1),
                ("switching", 2),
                ("composed", 1),
                ("bncbf", 1),
            ]:
                with self.subTest(
                    nominal=nominal.__name__, name=name, policy=policy
                ):
                    result = simulate(
                        example_commander(name, policy, nominal_controller=nominal),
                        duration=20,
                    )
                    np.testing.assert_array_equal(result.positions[0], (0, 0))
                    self.assertEqual(result.goal, (0, 5))
                    self.assertTrue(np.isfinite(result.positions).all())
                    self.assertTrue(
                        (np.linalg.norm(result.commands, axis=1) <= 0.5 + 1e-9).all()
                    )
                    clearance = (
                        np.abs(result.positions[:, 0])
                        + np.abs(result.positions[:, 1] - 2)
                        - 1
                    )
                    self.assertGreaterEqual(clearance.min(), -1e-8)
                    if name == "switching":
                        self.assertLess(result.goal_errors[-1], 0.1)

    def test_cli_configures_switching_policy_and_can_show_plot(self):
        for filter_args, policy in (
            ([], 1),
            (["--switchcbf", "1"], 1),
            (["--switchcbf", "2"], 2),
        ):
            with (
                self.subTest(filter_args=filter_args),
                patch.object(simulation, "plot_trajectory") as plot,
                patch("builtins.print"),
            ):
                result = main(
                    [
                        *filter_args,
                        "--initial-barrier-index",
                        "2",
                        "--nominal-controller",
                        "pi",
                        "--duration",
                        "0.1",
                        "--show",
                    ]
                )
                self.assertEqual(result.filter_name, "SwitchingCBFFilter")
                self.assertEqual(result.nominal_name, "PIGoalController")
                self.assertEqual(result.policy, policy)
                self.assertEqual(result.active_indices[0], 2)
                self.assertEqual(len(result.commands), 5)
                plot.assert_called_once_with(result, save_path=None, show=True)

    def test_quantization_changes_feedback_only(self):
        commander = VxVyCommander(
            PGoalController(kp=0.4), goal=(0, 2), position_resolution=0.1
        )
        result = simulate(commander, start=(0.123, 0.234), duration=0.1)
        np.testing.assert_allclose(result.positions[0], (0.123, 0.234))
        np.testing.assert_allclose(result.feedback_positions[0], (0.1, 0.2))
        np.testing.assert_allclose(
            np.diff(result.positions, axis=0), DT * result.commands, atol=1e-15
        )

    def test_invalid_horizon_and_domain_are_reported(self):
        for duration in (0, -1, 0.03, float("nan")):
            with self.assertRaises(ValueError):
                simulate(VxVyCommander(), duration=duration)
        with self.assertRaises(ValueError):
            simulate(example_commander(), start=(0, 2), duration=0.1)

    def test_cli_accepts_start_and_quantization_and_can_save_plot(self):
        for flag, filter_name in (
            ("--bncbf", "BNCBFFilter"),
            ("--compcbf", "ComposedCBFFilter"),
        ):
            with (
                self.subTest(flag=flag),
                patch.object(simulation, "plot_trajectory") as plot,
                patch("builtins.print"),
            ):
                result = main(
                    [
                        flag,
                        "--start",
                        "-4",
                        "0",
                        "--duration",
                        "0.1",
                        "--position-resolution",
                        "0.01",
                        "--save-plot",
                        "trajectory.png",
                    ]
                )
                self.assertEqual(result.filter_name, filter_name)
                self.assertEqual(result.position_resolution, 0.01)
                np.testing.assert_array_equal(result.positions[0], (-4, 0))
                plot.assert_called_once_with(
                    result, save_path=Path("trajectory.png"), show=False
                )

    def test_cli_reports_invalid_settings_as_argument_errors(self):
        for args in (
            ["--nominal-controller", "invalid"],
            ["--switchcbf", "3"],
            ["--none", "--switchcbf", "1"],
            ["--bncbf", "--compcbf"],
            ["--duration", "0.03"],
            ["--start", "0", "2"],
        ):
            with self.subTest(args=args), patch("sys.stderr"):
                with self.assertRaises(SystemExit) as raised:
                    main(args)
                self.assertEqual(raised.exception.code, 2)

    def test_plot_contains_one_run_in_one_figure(self):
        import matplotlib

        matplotlib.use("Agg", force=True)
        import matplotlib.pyplot as plt

        result = simulate(example_commander(), duration=0.1)
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "one_run.png"
            with patch.object(plt, "subplots", wraps=plt.subplots) as subplots:
                figure = plot_trajectory(result, output, show=False)
            self.assertEqual(subplots.call_count, 1)
            self.assertEqual(len(figure.axes), 1)
            np.testing.assert_array_equal(
                figure.axes[0].patches[0].get_xy()[:4],
                ((0, 3), (1, 2), (0, 1), (-1, 2)),
            )
            self.assertEqual(
                sum(
                    line.get_label() == "Simulated trajectory"
                    for line in figure.axes[0].lines
                ),
                1,
            )
            self.assertGreater(output.stat().st_size, 1000)


if __name__ == "__main__":
    unittest.main()
