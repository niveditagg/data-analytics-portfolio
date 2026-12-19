"""Prompt-engineered GenAI Underwriting Copilot with counterfactual sensitivity."""

import os
from typing import Any
import pandas as pd
from sklearn.pipeline import Pipeline


SYSTEM_PROMPT = """You are a senior Credit Risk & Financial Underwriting Copilot.
Given an applicant's financial profile, ML-predicted default probability, K-Means risk persona,
and verified counterfactual sensitivities, produce a concise, auditable underwriting memo.
Cite exact numbers from the input. Never invent metrics."""


def classify_risk_tier(prob_default: float) -> tuple[str, str]:
    """Map default probability to risk tier and underwriting decision."""
    if prob_default < 0.25:
        return "LOW RISK", "APPROVE (Standard Terms)"
    if prob_default < 0.55:
        return "MODERATE RISK", "MANUAL REVIEW / CONDITIONAL APPROVAL"
    return "HIGH RISK", "DECLINE / REQUIRE COLLATERAL"


def compute_counterfactuals(applicant_row: pd.Series, model_pipe: Pipeline) -> list[dict[str, Any]]:
    """Simulate realistic what-if financial improvements using the trained ML model."""
    base_df = pd.DataFrame([applicant_row])
    base_prob = float(model_pipe.predict_proba(base_df)[0, 1])

    scenarios = []
    if applicant_row["credit_utilization"] > 0.35:
        mod = applicant_row.copy()
        mod["credit_utilization"] = 0.30
        new_prob = float(model_pipe.predict_proba(pd.DataFrame([mod]))[0, 1])
        scenarios.append(
            {
                "action": f"Reduce credit utilization from {applicant_row['credit_utilization']:.0%} to 30%",
                "new_prob": new_prob,
                "delta_pp": round((new_prob - base_prob) * 100, 2),
            }
        )

    if applicant_row["debt_to_income"] > 0.35:
        mod = applicant_row.copy()
        mod["debt_to_income"] = round(max(0.25, applicant_row["debt_to_income"] - 0.12), 3)
        new_prob = float(model_pipe.predict_proba(pd.DataFrame([mod]))[0, 1])
        scenarios.append(
            {
                "action": (
                    f"Lower Debt-to-Income (DTI) from {applicant_row['debt_to_income']:.0%} "
                    f"to {mod['debt_to_income']:.0%}"
                ),
                "new_prob": new_prob,
                "delta_pp": round((new_prob - base_prob) * 100, 2),
            }
        )

    mod = applicant_row.copy()
    mod["savings_balance_inr"] = int(applicant_row["savings_balance_inr"] * 1.4)
    mod["savings_to_loan"] = round(mod["savings_balance_inr"] / mod["loan_amount_inr"], 4)
    new_prob = float(model_pipe.predict_proba(pd.DataFrame([mod]))[0, 1])
    scenarios.append(
        {
            "action": "Increase liquid savings buffer by 40%",
            "new_prob": new_prob,
            "delta_pp": round((new_prob - base_prob) * 100, 2),
        }
    )

    scenarios.sort(key=lambda s: s["delta_pp"])
    return scenarios


def build_structured_prompt(
    applicant: pd.Series,
    prob_default: float,
    tier: str,
    decision: str,
    counterfactuals: list[dict[str, Any]],
) -> str:
    """Build a few-shot, chain-of-thought underwriting prompt for LLM APIs."""
    cf_lines = "\n".join(
        f"- {c['action']} -> New PD: {c['new_prob']:.1%} ({c['delta_pp']:+.2f} pp)"
        for c in counterfactuals
    )
    return (
        f"{SYSTEM_PROMPT}\n\n"
        f"Applicant ID: {applicant['applicant_id']}\n"
        f"Risk Persona (K-Means): {applicant.get('risk_persona', 'N/A')}\n"
        f"Annual Income: INR {applicant['annual_income_inr']:,} | Loan Amount: INR {applicant['loan_amount_inr']:,}\n"
        f"Debt-to-Income: {applicant['debt_to_income']:.1%} | Credit Utilization: {applicant['credit_utilization']:.1%}\n"
        f"Late Payments (2yr): {applicant['late_payments_2yr']} | Purpose: {applicant['loan_purpose']}\n"
        f"ML Predicted Default Probability: {prob_default:.1%} ({tier} -> {decision})\n"
        f"Verified Counterfactuals:\n{cf_lines}\n"
    )


def generate_underwriting_memo(
    applicant: pd.Series,
    model_pipe: Pipeline,
    use_live_llm: bool = False,
) -> str:
    """Generate an auditable underwriting memo (offline deterministic or live OpenAI if configured)."""
    prob_default = float(model_pipe.predict_proba(pd.DataFrame([applicant]))[0, 1])
    tier, decision = classify_risk_tier(prob_default)
    counterfactuals = compute_counterfactuals(applicant, model_pipe)
    prompt = build_structured_prompt(applicant, prob_default, tier, decision, counterfactuals)

    if use_live_llm and os.getenv("OPENAI_API_KEY"):
        try:
            from openai import OpenAI  # optional runtime import

            client = OpenAI()
            resp = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[{"role": "user", "content": prompt}],
                temperature=0.2,
            )
            return resp.choices[0].message.content or ""
        except Exception:
            pass  # Fall back cleanly to deterministic grounded memo

    drivers = []
    if applicant["debt_to_income"] >= 0.45:
        drivers.append(f"Elevated Debt-to-Income ratio ({applicant['debt_to_income']:.1%})")
    if applicant["credit_utilization"] >= 0.55:
        drivers.append(f"High revolving credit utilization ({applicant['credit_utilization']:.1%})")
    if applicant["late_payments_2yr"] >= 2:
        drivers.append(f"Recent delinquency history ({applicant['late_payments_2yr']} late payments in 2 yrs)")
    if not drivers:
        drivers.append(
            f"Healthy repayment profile (DTI {applicant['debt_to_income']:.1%}, "
            f"Utilization {applicant['credit_utilization']:.1%})"
        )

    cf_bullets = "\n".join(
        f"  - **{c['action']}** → Projected Default Prob: `{c['new_prob']:.1%}` (`{c['delta_pp']:+.2f} pp`)"
        for c in counterfactuals
    )

    return (
        f"### Underwriting Memo — {applicant['applicant_id']}\n"
        f"- **Decision:** `{decision}` | **Risk Tier:** `{tier}` | **PD:** `{prob_default:.1%}`\n"
        f"- **K-Means Persona:** {applicant.get('risk_persona', 'N/A')} | **Purpose:** {applicant['loan_purpose']}\n"
        f"- **Financial Snapshot:** Income `INR {applicant['annual_income_inr']:,}` | "
        f"Loan `INR {applicant['loan_amount_inr']:,}` | DTI `{applicant['debt_to_income']:.1%}` | "
        f"Utilization `{applicant['credit_utilization']:.1%}` | Late Payments `{applicant['late_payments_2yr']}`\n"
        f"- **Key Risk Drivers:** {'; '.join(drivers)}\n"
        f"- **Counterfactual Action Plan (Model-Verified):**\n{cf_bullets}\n"
    )
