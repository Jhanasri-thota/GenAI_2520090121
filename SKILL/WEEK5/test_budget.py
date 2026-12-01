import os
from pathlib import Path
import unittest
from unittest.mock import patch

from budget import FeatureBudget, format_report


class TestFeatureBudget(unittest.TestCase):
    def make_budget(self, **overrides):
        values = dict(
            requests_per_day=1000,
            avg_input_tokens=1000,
            avg_output_tokens=500,
            peak_requests_per_minute=10,
            input_price_per_million=1.0,
            output_price_per_million=2.0,
            rpm_limit=100,
            tpm_limit=50000,
            monthly_budget_usd=100,
            daily_budget_usd=5,
            safety_margin_percent=20,
        )
        values.update(overrides)
        return FeatureBudget(**values)

    def test_cost_estimate(self):
        result = self.make_budget().calculate()
        self.assertAlmostEqual(result["daily_cost_usd"], 2.0)
        self.assertAlmostEqual(result["monthly_cost_usd"], 60.0)

    def test_capacity_passes(self):
        result = self.make_budget().calculate()
        self.assertTrue(result["rpm_ok"])
        self.assertTrue(result["tpm_ok"])

    def test_rpm_limit_fails(self):
        result = self.make_budget(rpm_limit=5).calculate()
        self.assertFalse(result["rpm_ok"])

    def test_monthly_budget_fails(self):
        result = self.make_budget(monthly_budget_usd=20).calculate()
        self.assertFalse(result["monthly_budget_ok"])

    def test_tpm_limit_fails(self):
        result = self.make_budget(tpm_limit=10000).calculate()
        self.assertFalse(result["tpm_ok"])

    def test_daily_budget_fails(self):
        result = self.make_budget(daily_budget_usd=2.0).calculate()
        self.assertFalse(result["daily_budget_ok"])

    def test_negative_assumptions_raise_value_error(self):
        with self.assertRaises(ValueError):
            self.make_budget(requests_per_day=-1).calculate()
        with self.assertRaises(ValueError):
            self.make_budget(safety_margin_percent=-5).calculate()
        with self.assertRaises(ValueError):
            self.make_budget(input_price_per_million=-0.1).calculate()

    def test_recommendation_go_and_no_go(self):
        passing = self.make_budget().calculate()
        failing = self.make_budget(monthly_budget_usd=20).calculate()
        self.assertIn("GO - WITHIN configured planning limits.", format_report(passing))
        self.assertIn("NO-GO - REVISE assumptions, limits, or design before build.", format_report(failing))

    @patch.dict(
        os.environ,
        {
            "INPUT_PRICE_PER_MILLION": "0.30",
            "OUTPUT_PRICE_PER_MILLION": "1.20",
            "REQUESTS_PER_DAY": "2000",
            "AVG_INPUT_TOKENS": "1200",
            "AVG_OUTPUT_TOKENS": "300",
            "PEAK_REQUESTS_PER_MINUTE": "30",
            "RPM_LIMIT": "60",
            "TPM_LIMIT": "100000",
            "MONTHLY_BUDGET_USD": "50",
            "DAILY_BUDGET_USD": "2",
            "SAFETY_MARGIN_PERCENT": "20",
        },
        clear=True,
    )
    def test_from_env_uses_configured_values(self):
        budget = FeatureBudget.from_env(env_path=Path("nonexistent.env"))
        result = budget.calculate()
        self.assertEqual(result["total_tokens_day"], 3_000_000)
        self.assertAlmostEqual(result["daily_cost_usd"], 1.44)
        self.assertAlmostEqual(result["monthly_cost_usd"], 43.20)
        self.assertAlmostEqual(result["peak_rpm_with_margin"], 36.0)
        self.assertAlmostEqual(result["peak_tpm_with_margin"], 54_000.0)


if __name__ == "__main__":
    unittest.main()
