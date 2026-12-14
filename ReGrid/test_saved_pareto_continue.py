import types
import unittest
from unittest.mock import Mock, patch

from pareto_selection_gui import ParetoSelectionApp
from open_saved_pareto import _spawn_headless_continue


class SavedParetoContinueTests(unittest.TestCase):
    def test_continue_quits_event_loop_before_destroying_window(self):
        app = ParetoSelectionApp.__new__(ParetoSelectionApp)
        app._closed = False
        app._continue_generations_var = Mock()
        app._continue_generations_var.get.return_value = "3"
        events = []
        app.root = Mock()
        app.root.quit.side_effect = lambda: events.append("quit")
        app.root.winfo_exists.return_value = True
        app.root.destroy.side_effect = lambda: events.append("destroy")
        app._cleanup_tk_resources = lambda: events.append("cleanup")
        with patch("pareto_selection_gui.gc.collect"), patch("builtins.print"):
            app._on_continue_generations()
        self.assertEqual(events, ["quit", "cleanup", "destroy"])
        self.assertTrue(app.result.continue_requested)
        self.assertEqual(app.result.continue_generations, 3)
        app._close_window()
        self.assertEqual(app.root.quit.call_count, 1)

    def test_child_process_is_unbuffered_and_preserves_checkpoint_arguments(self):
        args = types.SimpleNamespace(output_dir="outputs", unitled_path="unitled.py",
                                     pareto_json="saved.json", metrics_csv="saved.csv")
        with patch("open_saved_pareto.subprocess.run") as run, patch("builtins.print"):
            _spawn_headless_continue(args, 3)
        cmd = run.call_args.args[0]
        self.assertEqual(cmd[1], "-u")
        self.assertEqual(cmd[cmd.index("--continue-generations")+1], "3")
        self.assertEqual(cmd[cmd.index("--pareto-json")+1], "saved.json")
        self.assertEqual(cmd[cmd.index("--metrics-csv")+1], "saved.csv")
        self.assertEqual(run.call_args.kwargs["env"]["PYTHONUNBUFFERED"], "1")
        self.assertTrue(run.call_args.kwargs["check"])


if __name__ == "__main__":
    unittest.main()
