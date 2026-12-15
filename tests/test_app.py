"""Headless Streamlit checks using the real artifact, with training forbidden."""

from pathlib import Path
import unittest
from unittest.mock import patch

from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from streamlit.testing.v1 import AppTest

from features import DEFAULTS, HIGH_RISK, LOW_RISK

APP = Path(__file__).resolve().parents[1] / "app.py"


class AppTests(unittest.TestCase):
    def setUp(self):
        for estimator in (Pipeline, KNeighborsClassifier):
            self.enterContext(
                patch.object(estimator, "fit", side_effect=AssertionError("Unexpected training"))
            )
        self.ui = AppTest.from_file(str(APP), default_timeout=20).run()
        self.assert_view("Ready to predict")

    def assert_view(self, text):
        self.assertFalse(self.ui.exception)
        self.assertIn(text, " ".join(part.value for part in self.ui.html))

    def button(self, label):
        return next(button for button in self.ui.button if button.label == label)

    def test_examples_require_predict_and_reset_clears_result(self):
        for button, values, result in [
            ("Example 1 — Low-risk customer", LOW_RISK, "stay"),
            ("Example 2 — High-risk customer", HIGH_RISK, "churn"),
            ("Reset", DEFAULTS, "stay"),
        ]:
            self.button(button).click().run()
            self.assert_view("Ready to predict")
            for widget in [*self.ui.text_input, *self.ui.selectbox]:
                self.assertEqual(str(widget.value), str(values[widget.key]))
            for _ in range(2):
                self.button("Predict").click().run()
                self.assert_view(f"Customer is likely to {result}.")

    def test_invalid_edit_clears_result_and_blocks_prediction(self):
        self.button("Predict").click().run()
        for bad in ["-1", "256", "3.1", "NaN", ""]:
            self.ui.text_input(key="Frequency of use").set_value(bad).run()
            self.assert_view("Check your inputs")
            self.assertTrue(self.ui.error)
            self.assertTrue(self.button("Predict").disabled)
        self.ui.text_input(key="Frequency of use").set_value("0").run()
        self.assert_view("0.00 s")
        self.assertFalse(self.ui.error)
        self.assertFalse(self.button("Predict").disabled)
        self.button("Predict").click().run()
        self.assert_view("Customer is likely to stay.")

    def test_custom_values_and_decimal_comma(self):
        self.ui.text_input(key="Frequency of use").set_value("60")
        self.ui.text_input(key="Seconds of Use").set_value("2419")
        self.ui.text_input(key="Customer Value").set_value("295,245")
        self.ui.selectbox(key="Tariff Plan").select(2).run()
        self.assert_view("40.32 s")
        self.button("Predict").click().run()
        self.assert_view("Customer is likely to stay.")
