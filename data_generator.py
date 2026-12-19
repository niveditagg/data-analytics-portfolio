"""Synthetic credit underwriting dataset generator for FinRisk AI Copilot."""

from pathlib import Path
import numpy as np
import pandas as pd


LOAN_PURPOSES = ["Debt_Consolidation", "Home_Improvement", "Business", "Education", "Medical"]
PURPOSE_RISK_OFFSET = {
    "Debt_Consolidation": 0.25,
    "Business": 0.30,
    "Medical": 0.15,
    "Home_Improvement": -0.10,
    "Education": -0.05,
}


def generate_credit_dataset(n_samples: int = 5000, seed: int = 42) -> pd.DataFrame:
    """Generate a reproducible synthetic loan underwriting dataset."""
    rng = np.random.default_rng(seed)

    annual_income = np.round(rng.lognormal(mean=13.4, sigma=0.48, size=n_samples), -2)  # INR ~3L-25L+
    annual_income = np.clip(annual_income, 240_000, 3_600_000)

    employment_years = np.round(np.clip(rng.gamma(shape=2.4, scale=2.2, size=n_samples), 0.2, 25.0), 1)
    credit_history_months = np.round(
        np.clip(12 + employment_years * 9.5 + rng.normal(0, 18, size=n_samples), 6, 300)
    ).astype(int)

    loan_amount = np.round(
        np.clip(annual_income * rng.uniform(0.18, 0.85, size=n_samples), 50_000, 2_500_000), -3
    )
    debt_to_income = np.round(
        np.clip(rng.beta(a=2.3, b=4.2, size=n_samples) * 0.85 + 0.05, 0.05, 0.88), 3
    )
    credit_utilization = np.round(
        np.clip(rng.beta(a=2.0, b=3.1, size=n_samples), 0.02, 0.99), 3
    )
    late_payments_2yr = rng.poisson(
        lam=np.clip(0.15 + 1.8 * credit_utilization + 0.9 * debt_to_income, 0.1, 3.5)
    )
    savings_balance = np.round(
        np.clip(annual_income * rng.uniform(0.05, 0.65, size=n_samples) * (1.15 - credit_utilization), 5_000, 2_000_000),
        -2,
    )
    loan_purpose = rng.choice(LOAN_PURPOSES, size=n_samples, p=[0.34, 0.22, 0.18, 0.14, 0.12])
    purpose_offset = np.array([PURPOSE_RISK_OFFSET[p] for p in loan_purpose])

    # Log-odds model for realistic default behavior
    loan_to_income = loan_amount / annual_income
    savings_to_loan = savings_balance / loan_amount

    logit = (
        -3.15
        + 3.10 * debt_to_income
        + 2.35 * credit_utilization
        + 0.42 * late_payments_2yr
        + 0.95 * loan_to_income
        - 0.65 * np.minimum(savings_to_loan, 1.5)
        - 0.006 * credit_history_months
        - 0.05 * employment_years
        + purpose_offset
        + rng.normal(0, 0.35, size=n_samples)
    )
    prob_default = 1.0 / (1.0 + np.exp(-logit))
    defaulted = (rng.uniform(0, 1, size=n_samples) < prob_default).astype(int)

    df = pd.DataFrame(
        {
            "applicant_id": [f"APP-{10001 + i}" for i in range(n_samples)],
            "annual_income_inr": annual_income.astype(int),
            "loan_amount_inr": loan_amount.astype(int),
            "debt_to_income": debt_to_income,
            "credit_utilization": credit_utilization,
            "credit_history_months": credit_history_months,
            "employment_years": employment_years,
            "late_payments_2yr": late_payments_2yr,
            "savings_balance_inr": savings_balance.astype(int),
            "loan_purpose": loan_purpose,
            "defaulted": defaulted,
        }
    )
    return df


def save_dataset(output_path: Path, n_samples: int = 5000, seed: int = 42) -> pd.DataFrame:
    """Generate and persist the dataset to CSV."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df = generate_credit_dataset(n_samples=n_samples, seed=seed)
    df.to_csv(output_path, index=False)
    return df
