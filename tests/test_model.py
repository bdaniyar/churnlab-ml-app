"""Inference checks run everywhere. Reproduction checks use the optional original CSV."""

from hashlib import sha256
import unittest

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from features import AVERAGE, BOUNDS, DEFAULTS, HIGH_RISK, LOW_RISK, customer_row
from scripts.export_model import CSV, MODEL, REFERENCE_PREDICTIONS, build_pipeline, load_split


class InferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pipeline = joblib.load(MODEL)

    def test_fitted_pipeline_and_schema(self):
        self.assertIsInstance(self.pipeline, Pipeline)
        self.assertEqual(self.pipeline.feature_names_in_.tolist(), [*BOUNDS, AVERAGE])
        prep = self.pipeline.named_steps["preprocessing"]
        knn = self.pipeline.named_steps["model"]
        self.assertIsInstance(prep, ColumnTransformer)
        self.assertIsInstance(prep.named_transformers_["numerical"], StandardScaler)
        self.assertEqual(prep.transformers[1][1:], ("passthrough", ["Complains"]))
        encoder = prep.named_transformers_["categorical"]
        self.assertIsInstance(encoder, OneHotEncoder)
        self.assertEqual(encoder.drop, "if_binary")
        self.assertEqual(encoder.handle_unknown, "ignore")
        self.assertIsInstance(knn, KNeighborsClassifier)
        self.assertEqual((knn.n_neighbors, knn.n_samples_fit_), (5, 2280))
        self.assertEqual(knn.classes_.tolist(), [0, 1])

    def test_examples(self):
        for values, label, average in [(LOW_RISK, 0, 55), (HIGH_RISK, 1, 53)]:
            with self.subTest(label=label):
                row = customer_row(values)
                self.assertEqual(row.at[0, AVERAGE], average)
                self.assertEqual(self.pipeline.predict(row)[0], label)
                self.assertEqual(self.pipeline.predict_proba(row)[0, label], 1.0)

    def test_custom_customer(self):
        values = {
            **DEFAULTS,
            "Tariff Plan": 2,
            "Customer Value": 295.245,
            "Seconds of Use": 2419,
            "Frequency of use": 60,
        }
        row = customer_row(values)
        self.assertEqual(row.at[0, "Tariff Plan"], "Contractual")
        self.assertEqual(row.at[0, "Status"], "Active")
        self.assertAlmostEqual(row.at[0, AVERAGE], 2419 / 60)
        self.assertEqual(self.pipeline.predict(row)[0], 0)

    def test_zero_calls(self):
        for seconds in [0, 120]:
            row = customer_row({**DEFAULTS, "Frequency of use": 0, "Seconds of Use": seconds})
            self.assertEqual(row.at[0, AVERAGE], 0)
            self.assertIn(self.pipeline.predict(row)[0], [0, 1])

    def test_limits(self):
        for name, (low, high) in BOUNDS.items():
            with self.subTest(field=name):
                for value in [low, high]:
                    customer_row({**DEFAULTS, name: value})
                for value in [low - 1, high + 1]:
                    with self.assertRaises(ValueError):
                        customer_row({**DEFAULTS, name: value})

    def test_invalid_inputs(self):
        for invalid in [None, "1", True, np.nan, np.inf, 1.5]:
            with self.subTest(value=invalid), self.assertRaises(ValueError):
                customer_row({**DEFAULTS, "Age Group": invalid})
        with self.assertRaises(ValueError):
            customer_row({})
        with self.assertRaises(ValueError):
            customer_row({**DEFAULTS, AVERAGE: 60})


@unittest.skipUnless(CSV.is_file(), "Original UCI CSV is optional")
class ReproductionTests(unittest.TestCase):
    def test_input_ranges_and_examples(self):
        raw = pd.read_csv(CSV)
        raw.columns = [" ".join(name.split()) for name in raw.columns]
        for name, bounds in BOUNDS.items():
            self.assertEqual((raw[name].min(), raw[name].max()), bounds, name)
        for index, example in [(687, LOW_RISK), (1331, HIGH_RISK)]:
            self.assertEqual(raw.loc[index, list(BOUNDS)].to_dict(), example)

    def test_week_4_parity(self):
        train, test, y_train, y_test = load_split()
        self.assertEqual((train.shape, test.shape), ((2280, 13), (570, 13)))
        refit = build_pipeline(train).fit(train, y_train)
        folds = StratifiedKFold(5, shuffle=True, random_state=42)
        scores = cross_val_score(refit, train, y_train, cv=folds, scoring="f1")
        self.assertEqual((round(scores.mean(), 4), round(scores.std(), 4)), (0.8260, 0.0411))
        saved = joblib.load(MODEL)
        predictions = saved.predict(test)
        shares = saved.predict_proba(test)
        np.testing.assert_array_equal(predictions, refit.predict(test))
        np.testing.assert_array_equal(shares, refit.predict_proba(test))
        self.assertEqual(confusion_matrix(y_test, predictions).tolist(), [[463, 18], [15, 74]])
        # Hash the 570 labels and churn vote counts in the original notebook's split order.
        votes = np.rint(shares[:, 1] * 5).astype("uint8")
        digest = sha256(predictions.astype("uint8").tobytes()).hexdigest()
        self.assertEqual(digest, REFERENCE_PREDICTIONS)
        self.assertEqual(
            sha256(votes.tobytes()).hexdigest(),
            "ca477c3e8db01a08581f475cf4d706a22e36d5c07ddf8352a438c78087db94e2",
        )
