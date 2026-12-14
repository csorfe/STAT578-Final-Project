import math
import unittest

import numpy as np

from evaluate_scale_sensitivity import response


class ForecastResponseTests(unittest.TestCase):
    def test_uniform_log_shift_has_no_relative_drift(self):
        reference = np.arange(6, dtype=float)
        values = response(reference, reference + math.log(2), 2.0, 3)
        self.assertAlmostEqual(values["mean_common_log_forecast_change_per_log_scale"], 1.0)
        self.assertAlmostEqual(values["relative_root_mean_square_change"], 0.0)
        self.assertAlmostEqual(values["common_root_mean_square_change"], math.log(2))

    def test_zero_mean_industry_changes_have_no_common_drift(self):
        reference = np.arange(6, dtype=float)
        delta = np.tile([-0.5, 0.0, 0.5], 2)
        values = response(reference, reference + delta, 0.5, 3)
        self.assertAlmostEqual(values["common_root_mean_square_change"], 0.0)
        self.assertAlmostEqual(values["relative_root_mean_square_change"], np.sqrt(1/6))


if __name__ == "__main__":
    unittest.main()
