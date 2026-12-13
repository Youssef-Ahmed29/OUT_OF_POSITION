"""Prediction page behaviour, with a fake model hub (no training). Run: python -m unittest discover tests"""
import sys
import tempfile
import tkinter as tk
import unittest
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ui import animations, theme  # noqa: E402
from ui.pages.predict import SHORT, PredictPage  # noqa: E402
from ui.player_csv import read_player  # noqa: E402

FEATURES = ["Height", "Pass Success Rate"]


class FakeHub(SimpleNamespace):
    def predict(self, model, values):
        self.calls.append((model, values))
        return "Defender", 90.0, [("Defender", 90.0), ("Midfielder", 10.0)]


class PredictPageTest(unittest.TestCase):
    def setUp(self):
        self.root = tk.Tk()
        self.root.withdraw()
        theme.init(self.root)
        animations.init(self.root)
        self.hub = FakeHub(features=FEATURES, medians=[183.0, 77.3], calls=[],
                           valid_ranges={"Height": (140, 220), "Pass Success Rate": (0, 100)},
                           model_names=["KNN", "Gradient Boosting"], best="Gradient Boosting",
                           examples={"Defender": pd.DataFrame([{"Height": 188.0, "Pass Success Rate": 80.5}])})
        self.page = PredictPage(self.root, self.hub)
        self.sliders = self.page.sliders

    def tearDown(self):
        self.root.destroy()

    def type_into(self, feature, text):
        self.sliders[feature].set_text(text, notify=True)

    def test_starts_on_medians_with_empty_result(self):
        self.assertEqual([s.raw() for s in self.sliders.values()], ["183", "77.3"])
        self.assertIsNone(self.page.last)

    def test_messages_and_no_prediction_on_bad_input(self):
        self.sliders["Height"].set_text("abc")
        self.sliders["Pass Success Rate"].set_text("140")
        self.page.predict()
        self.assertEqual(self.sliders["Height"].hint.cget("text"), "Enter a number")
        self.assertEqual(self.sliders["Pass Success Rate"].hint.cget("text"), "Must be 0–100")
        self.assertEqual(self.page.status.cget("text"), "Please fix 2 highlighted values.")
        self.assertEqual(self.hub.calls, [])

    def test_empty_inf_and_nan_rejected(self):
        for bad in ("", "inf", "nan"):
            self.sliders["Height"].set_text(bad)
            self.assertIsNone(self.sliders["Height"].value())

    def test_valid_input_uses_best_model_and_comma_decimal(self):
        self.sliders["Height"].set_text("185")
        self.sliders["Pass Success Rate"].set_text("81,5")
        self.page.predict()
        self.assertEqual(self.hub.calls, [("Gradient Boosting", [185.0, 81.5])])
        self.assertEqual(self.page.position.cget("text"), "Defender")

    def test_any_change_schedules_a_live_prediction(self):
        self.type_into("Height", "190")
        self.assertIsNotNone(self.page._job)
        self.page._run(announce=False)          # what the scheduled call does
        self.assertEqual(self.hub.calls[-1], ("Gradient Boosting", [190.0, 77.3]))

    def test_clear_resets_to_medians_and_empty_result(self):
        self.sliders["Height"].set_text("abc")
        self.page.predict()
        self.page.clear()
        self.assertEqual([s.raw() for s in self.sliders.values()], ["183", "77.3"])
        self.assertFalse(self.sliders["Height"].error)
        self.assertIsNone(self.page.last)

    def test_sample_shows_ground_truth_until_a_value_is_edited(self):
        self.page.fill_position("Defender")
        self.assertEqual(self.page.truth.text, "✓  Ground Truth: Defender")
        self.assertTrue(self.page.truth.winfo_manager())
        self.type_into("Height", "190")
        self.assertFalse(self.page.truth.winfo_manager())
        self.type_into("Height", "188")          # back to the sample's value: the label does not return
        self.page._run(announce=False)
        self.assertFalse(self.page.truth.winfo_manager())

    def test_invalid_edit_after_a_prediction_marks_result_outdated(self):
        self.page.predict()
        self.type_into("Height", "500")
        self.page._run(announce=False)
        self.assertIn("Fix highlighted", self.page.badge.cget("text"))

    def test_compare_runs_every_model(self):
        self.page.predict()
        self.hub.calls.clear()
        self.page.toggle_compare()
        self.assertEqual([c[0] for c in self.hub.calls], ["KNN", "Gradient Boosting"])
        self.assertEqual(self.page.breakdown_title.cget("text"), "MODEL COMPARISON")


class PlayerCsvTest(unittest.TestCase):
    def write(self, text):
        handle = tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False, encoding="utf-8")
        handle.write(text)
        handle.close()
        self.addCleanup(Path(handle.name).unlink)
        return handle.name

    def test_form_names_semicolons_and_class_code(self):
        path = self.write("height;pass success;class\n191;82,5;2\n180;70;0\n")
        values, truth, rows = read_player(path, FEATURES, SHORT)
        self.assertEqual(values, {"Height": 191.0, "Pass Success Rate": 82.5})
        self.assertEqual((truth, rows), ("Goalkeeper", 2))

    def test_dataset_names_and_no_truth(self):
        path = self.write("Height,Pass Success Rate\n175,90\n")
        self.assertEqual(read_player(path, FEATURES, SHORT), ({"Height": 175.0, "Pass Success Rate": 90.0}, None, 1))

    def test_missing_column_is_reported(self):
        path = self.write("Height\n175\n")
        with self.assertRaisesRegex(ValueError, "Missing column: Pass Success Rate"):
            read_player(path, FEATURES, SHORT)


if __name__ == "__main__":
    unittest.main()
