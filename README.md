# FinRisk AI: Explainable Credit Risk & Underwriting Copilot

An end-to-end **AI Engineer + Data Analytics + Finance** portfolio project built in Python. It combines **inferential statistics (SciPy)**, **unsupervised customer segmentation (K-Means + Elbow Method)**, **6-model supervised ML benchmarking (Scikit-learn)**, and a **prompt-engineered GenAI Underwriting Copilot** with mathematically grounded counterfactual recommendations.

## Why This Project Stands Out (AI + Data + Finance)
- **For AI Engineer Roles**: Implements full ML pipeline (`ColumnTransformer`, `StandardScaler`, `OneHotEncoder`, 5-fold Stratified CV), benchmarks 6 classifiers, and integrates a structured few-shot/chain-of-thought prompt copilot with counterfactual sensitivity analysis (preventing LLM hallucination by grounding every number in the ML model).
- **For Data Analyst / Finance Roles**: Validates risk drivers using Welch's t-tests and one-way ANOVA, segments borrowers into actionable risk personas, and translates model outputs into clear credit decisions (`APPROVE`, `MANUAL REVIEW`, `DECLINE`).

## Quick Start
```bash
python run_pipeline.py
```

## Outputs Generated (`outputs/`)
- `01_elbow_segmentation.png` — K-Means Elbow inertia curve
- `02_model_roc_comparison.png` — ROC-AUC curves across all 6 classifiers
- `03_confusion_matrix_best.png` — Confusion matrix for the top-performing model
- `04_feature_importance.png` — Top 10 credit default risk drivers
- `hypothesis_tests.csv` — Welch t-tests & ANOVA p-values
- `cluster_profiles.csv` — K-Means borrower personas & default rates
- `model_benchmark.csv` — CV ROC-AUC, Test ROC-AUC, Accuracy, Precision, Recall, F1
- `sample_ai_memos.md` — Example AI-generated underwriting memos with counterfactuals

## Interview Talking Points
1. **Why `class_weight="balanced"` and Stratified K-Fold?** Credit default is imbalanced (~20% default rate). Accuracy alone is misleading; ROC-AUC and Recall on defaulters matter most to avoid costly false negatives.
2. **How do you prevent GenAI hallucinations in finance?** The LLM/copilot never guesses probabilities or advice—the ML model computes the exact Default Probability and simulates counterfactual "what-if" scenarios (e.g., lowering credit utilization to 30%), and the prompt formats those verified numbers into an auditable memo.
3. **Why Welch's t-test before ML?** It statistically proves (`p < 0.05`) that defaulters and non-defaulters have significantly different DTI, credit utilization, and delinquency distributions before feeding them into models.
