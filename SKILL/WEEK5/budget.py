from dataclasses import dataclass
import os
from pathlib import Path

from dotenv import load_dotenv


def _parse_int_env(name: str, default: str = "0") -> int:
    raw = os.getenv(name, default)
    try:
        return int(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Environment variable {name} must be an integer, got {raw!r}.") from exc


def _parse_float_env(name: str, default: str = "0") -> float:
    raw = os.getenv(name, default)
    try:
        return float(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Environment variable {name} must be a number, got {raw!r}.") from exc


@dataclass
class FeatureBudget:
    """Calculates daily/monthly token volume, API cost, capacity checks, and GO/NO-GO status."""

    requests_per_day: int
    avg_input_tokens: int
    avg_output_tokens: int
    peak_requests_per_minute: int
    input_price_per_million: float
    output_price_per_million: float
    rpm_limit: int
    tpm_limit: int
    monthly_budget_usd: float
    daily_budget_usd: float
    safety_margin_percent: float

    @classmethod
    def from_env(cls, env_path=None):
        if env_path is None:
            env_path = Path(__file__).resolve().with_name(".env")
        load_dotenv(dotenv_path=env_path, override=True)

        return cls(
            requests_per_day=_parse_int_env("REQUESTS_PER_DAY", "0"),
            avg_input_tokens=_parse_int_env("AVG_INPUT_TOKENS", "0"),
            avg_output_tokens=_parse_int_env("AVG_OUTPUT_TOKENS", "0"),
            peak_requests_per_minute=_parse_int_env("PEAK_REQUESTS_PER_MINUTE", "0"),
            input_price_per_million=_parse_float_env("INPUT_PRICE_PER_MILLION", "0"),
            output_price_per_million=_parse_float_env("OUTPUT_PRICE_PER_MILLION", "0"),
            rpm_limit=_parse_int_env("RPM_LIMIT", "0"),
            tpm_limit=_parse_int_env("TPM_LIMIT", "0"),
            monthly_budget_usd=_parse_float_env("MONTHLY_BUDGET_USD", "0"),
            daily_budget_usd=_parse_float_env("DAILY_BUDGET_USD", "0"),
            safety_margin_percent=_parse_float_env("SAFETY_MARGIN_PERCENT", "20"),
        )

    def calculate(self):
        if min(
            self.requests_per_day,
            self.avg_input_tokens,
            self.avg_output_tokens,
            self.peak_requests_per_minute,
        ) < 0:
            raise ValueError("Usage assumptions cannot be negative.")
        if min(
            self.input_price_per_million,
            self.output_price_per_million,
            self.rpm_limit,
            self.tpm_limit,
            self.monthly_budget_usd,
            self.daily_budget_usd,
        ) < 0:
            raise ValueError("Rates, limits, and budgets cannot be negative.")
        if self.safety_margin_percent < 0:
            raise ValueError("Safety margin cannot be negative.")

        input_day = self.requests_per_day * self.avg_input_tokens
        output_day = self.requests_per_day * self.avg_output_tokens

        daily_cost = (
            input_day * self.input_price_per_million
            + output_day * self.output_price_per_million
        ) / 1_000_000

        monthly_cost = daily_cost * 30
        margin = 1 + self.safety_margin_percent / 100

        peak_rpm = self.peak_requests_per_minute * margin
        peak_tpm = (
            self.peak_requests_per_minute
            * (self.avg_input_tokens + self.avg_output_tokens)
            * margin
        )

        return {
            "input_tokens_day": input_day,
            "output_tokens_day": output_day,
            "total_tokens_day": input_day + output_day,
            "daily_cost_usd": daily_cost,
            "monthly_cost_usd": monthly_cost,
            "daily_cost_with_margin_usd": daily_cost * margin,
            "monthly_cost_with_margin_usd": monthly_cost * margin,
            "peak_rpm_with_margin": peak_rpm,
            "peak_tpm_with_margin": peak_tpm,
            "rpm_ok": peak_rpm <= self.rpm_limit,
            "tpm_ok": peak_tpm <= self.tpm_limit,
            "daily_budget_ok": daily_cost * margin <= self.daily_budget_usd,
            "monthly_budget_ok": monthly_cost * margin <= self.monthly_budget_usd,
        }


def format_report(result):
    lines = [
        "\nTOKEN ECONOMICS REPORT",
        "-" * 35,
        f"Input tokens/day: {result['input_tokens_day']:,.0f}",
        f"Output tokens/day: {result['output_tokens_day']:,.0f}",
        f"Total tokens/day: {result['total_tokens_day']:,.0f}",
        f"Estimated daily cost: ${result['daily_cost_usd']:.4f}",
        f"Estimated monthly cost: ${result['monthly_cost_usd']:.2f}",
        f"Daily cost with margin: ${result['daily_cost_with_margin_usd']:.4f}",
        f"Monthly cost with margin: ${result['monthly_cost_with_margin_usd']:.2f}",
        f"Peak RPM with margin: {result['peak_rpm_with_margin']:.1f}",
        f"Peak TPM with margin: {result['peak_tpm_with_margin']:.0f}",
    ]

    checks = {
        "RPM capacity": result["rpm_ok"],
        "TPM capacity": result["tpm_ok"],
        "Daily budget": result["daily_budget_ok"],
        "Monthly budget": result["monthly_budget_ok"],
    }

    lines.append("\nCHECKS")
    for name, passed in checks.items():
        lines.append(f"{name}: {'PASS' if passed else 'REVIEW'}")

    if all(checks.values()):
        lines.append("\nRecommendation: GO - WITHIN configured planning limits.")
    else:
        lines.append("\nRecommendation: NO-GO - REVISE assumptions, limits, or design before build.")

    return "\n".join(lines)


def main():
    budget = FeatureBudget.from_env()
    result = budget.calculate()
    print(format_report(result))


if __name__ == "__main__":
    main()
