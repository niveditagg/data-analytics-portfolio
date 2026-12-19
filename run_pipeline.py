"""End-to-end runner for the FinRisk AI Credit Underwriting Copilot."""

from pathlib import Path
from ai_copilot import generate_underwriting_memo
from analytics_and_ml import (
    engineer_features,
    run_hypothesis_tests,
    run_kmeans_segmentation,
    train_and_benchmark_models,
)
from data_generator import save_dataset


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "credit_applications.csv"
OUTPUT_DIR = BASE_DIR / "outputs"


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Data Generation & Feature Engineering
    raw_df = save_dataset(DATA_PATH, n_samples=5000, seed=42)
    df = engineer_features(raw_df)
    print(f"[1/4] Generated {len(df):,} loan applications | Default rate: {df['defaulted'].mean():.2%}")

    # 2. Inferential Statistics & Hypothesis Testing
    hyp_df = run_hypothesis_tests(df)
    hyp_df.to_csv(OUTPUT_DIR / "hypothesis_tests.csv", index=False)
    print("\n[2/4] Statistical Hypothesis Tests (SciPy):")
    print(hyp_df.to_string(index=False))

    # 3. Unsupervised K-Means Segmentation
    segmented_df, cluster_profile = run_kmeans_segmentation(df, OUTPUT_DIR, n_clusters=4)
    cluster_profile.to_csv(OUTPUT_DIR / "cluster_profiles.csv", index=False)
    print("\n[3/4] K-Means Borrower Risk Personas:")
    print(cluster_profile.to_string(index=False))

    # 4. Supervised ML Benchmarking
    ml_results = train_and_benchmark_models(segmented_df, OUTPUT_DIR)
    benchmark_df = ml_results["benchmark_df"]
    benchmark_df.to_csv(OUTPUT_DIR / "model_benchmark.csv", index=False)
    best_name = ml_results["best_model_name"]
    best_pipe = ml_results["best_pipeline"]
    print(f"\n[4/4] Supervised ML Benchmark (Best Model: {best_name}):")
    print(benchmark_df.to_string(index=False))

    # 5. AI Copilot Underwriting Memos (Low, Moderate, High risk examples)
    x_test = ml_results["x_test"]
    test_probs = best_pipe.predict_proba(x_test)[:, 1]
    test_subset = segmented_df.loc[x_test.index].copy()
    test_subset["pred_prob"] = test_probs

    sample_indices = [
        test_subset["pred_prob"].idxmin(),
        (test_subset["pred_prob"] - 0.42).abs().idxmin(),
        test_subset["pred_prob"].idxmax(),
    ]
    memos = [generate_underwriting_memo(segmented_df.loc[idx], best_pipe) for idx in sample_indices]
    memos_md = "# FinRisk AI Copilot — Sample Underwriting Memos\n\n" + "\n---\n\n".join(memos)
    (OUTPUT_DIR / "sample_ai_memos.md").write_text(memos_md, encoding="utf-8")
    print(f"\nSaved all charts, CSV reports, and AI memos to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
