import csv
import io
from pathlib import Path
import tempfile
import unittest
import zipfile

import numpy as np
import pandas as pd

from risk_ssl.data import read_french_returns
from risk_ssl.features import build_panel, fit_standardizer, standardize


class ParserTests(unittest.TestCase):
    def test_weighting_panels_units_and_missing_codes(self):
        names = ["BusEq", *[f"I{i}" for i in range(29)]]
        buffer = io.StringIO()
        writer = csv.writer(buffer)
        writer.writerow(["Average Value Weighted Returns -- Daily"])
        writer.writerow(["", *names])
        writer.writerow(["20000103", 1.0, -99.99, *([0.5] * 28)])
        writer.writerow(["20000104", -2.0, -999, *([0.5] * 28)])
        writer.writerow([])
        writer.writerow(["Average Equal Weighted Returns -- Daily"])
        writer.writerow(["", *names])
        writer.writerow(["20000103", *([3.0] * 30)])
        writer.writerow(["20000104", *([4.0] * 30)])
        writer.writerow([])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "sample.zip"
            with zipfile.ZipFile(path, "w") as archive:
                archive.writestr("daily.csv", buffer.getvalue())
            value = read_french_returns(path, "value")
            equal = read_french_returns(path, "equal")
        self.assertEqual(value.shape, (2, 30))
        self.assertAlmostEqual(value.iloc[0, 0], 0.01)
        self.assertAlmostEqual(value.iloc[1, 0], -0.02)
        self.assertTrue(value["I0"].isna().all())
        self.assertAlmostEqual(equal.iloc[0, 0], 0.03)


class FeatureTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(578)
        self.dates = pd.bdate_range("2000-01-03", periods=220)
        self.returns = pd.DataFrame(
            rng.normal(0, [0.01, 0.02, 0.03], (220, 3)),
            index=pd.DatetimeIndex(self.dates, name="date"), columns=["A", "B", "BusEq"],
        )
        self.cfg = {
            "windows": [5, 20], "horizon": 3, "start": str(self.dates[25].date()),
            "end": str(self.dates[-1].date()), "train_end": str(self.dates[99].date()),
            "validation_end": str(self.dates[149].date()),
            "test_end": str(self.dates[-1].date()),
        }
        self.panel, self.metadata = build_panel(self.returns, self.cfg)

    def test_outcome_uses_exact_forward_window(self):
        t = 70
        row = self.panel[(self.panel.date == self.dates[t]) &
                         (self.panel.industry == "A")].iloc[0]
        expected = self.returns["A"].iloc[t + 1:t + 4].std(ddof=1)
        self.assertAlmostEqual(row.target_vol, expected)
        self.assertEqual(row.target_end_date, self.dates[t + 3])

    def test_changing_future_returns_does_not_change_past_features(self):
        modified = self.returns.copy()
        modified.iloc[71:] *= 10
        changed, _ = build_panel(modified, self.cfg)
        names = self.metadata["feature_columns"]
        before = self.panel[self.panel.date == self.dates[70]]
        after = changed[changed.date == self.dates[70]]
        np.testing.assert_allclose(before[names], after[names])
        np.testing.assert_allclose(after.target_vol, 10 * before.target_vol)

    def test_targets_do_not_cross_split_ends_and_dates_are_grouped(self):
        for name, end in [("train", self.cfg["train_end"]),
                          ("validation", self.cfg["validation_end"]),
                          ("test", self.cfg["test_end"])]:
            group = self.panel[self.panel.split == name]
            self.assertTrue((group.target_end_date <= pd.Timestamp(end)).all())
            self.assertTrue((group.target_end_date > group.date).all())
        self.assertTrue((self.panel.groupby("date").split.nunique() == 1).all())
        self.assertTrue((self.panel.groupby("date").size() == 3).all())

    def test_common_and_relative_targets_reconstruct_total(self):
        np.testing.assert_allclose(
            self.panel.target_log_vol,
            self.panel.target_common_log_vol + self.panel.target_relative_log_vol,
        )
        np.testing.assert_allclose(
            self.panel.groupby("date").target_relative_log_vol.mean(), 0, atol=1e-14,
        )

    def test_common_return_scaling_preserves_relative_risk(self):
        scaled, _ = build_panel(self.returns * 2, self.cfg)
        np.testing.assert_allclose(scaled.target_vol, self.panel.target_vol * 2)
        np.testing.assert_allclose(
            scaled.target_common_log_vol, self.panel.target_common_log_vol + np.log(2),
        )
        np.testing.assert_allclose(
            scaled.target_relative_log_vol, self.panel.target_relative_log_vol, atol=1e-13,
        )
        np.testing.assert_allclose(
            scaled.common_log_vol_20, self.panel.common_log_vol_20 + np.log(2),
        )
        np.testing.assert_allclose(
            scaled.relative_log_vol_20, self.panel.relative_log_vol_20, atol=1e-13,
        )

    def test_preprocessing_does_not_fit_validation_or_test(self):
        names = self.metadata["feature_columns"]
        original = fit_standardizer(self.panel, names)
        changed = self.panel.copy()
        changed.loc[changed.split != "train", names] = 1e9
        self.assertEqual(original, fit_standardizer(changed, names))
        train = self.panel[self.panel.split == "train"]
        np.testing.assert_allclose(standardize(train, original).mean(axis=0), 0, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
