"""Show predictive maintenance stages and their saved research outputs."""

import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT / "ai4i2020.csv"
STAGES = ("data", "features", "selection", "models", "evaluation", "ablations", "explainability")
FLOW = """Architecture | src/run_all_experiments.py
CSV -> row-wise feature engineering -> 80/20 split stratified by binary failure
  Training 80% -> binary feature ranking -> ranked subsets for ablations
               -> binary benchmark, then multiclass benchmark (10 columns each)
                  -> 5-fold CV within training (4 fit folds, 1 validation fold)
                  -> refit scaler and model on all training rows
  Holdout 20%  -> transform with training scaler -> score each final model
  Train + holdout -> three XGBoost ablations (fit on train, score on holdout)
  Figures -> binary XGBoost explanations on holdout -> LaTeX exports
Existing architecture figure (conceptual):"""


def heading(stage, status, module):
    print(f"\n=== {stage} | {status} ===\nModule: {module}")


def load_data(path):
    print(f"Dataset: {path}")
    from data_loader import load_ai4i_dataset

    return load_ai4i_dataset(path, local_only=True)


def split_data(frame):
    from sklearn.model_selection import train_test_split

    return train_test_split(frame, test_size=0.2, random_state=42, stratify=frame["Machine_failure"])


def data_stage(path):
    heading("Data loading", "LIVE", "src/data_loader.py")
    frame = load_data(path)
    print(f"Rows: {len(frame):,} | Columns: {len(frame.columns)}")
    print(frame["Machine failure"].value_counts().sort_index().rename(index={0: "No failure", 1: "Failure"}).to_string())


def features_stage(path):
    heading("Feature engineering and split", "LIVE", "src/feature_engineering.py, src/run_all_experiments.py")
    raw_frame = load_data(path)
    from feature_engineering import engineer_features, get_feature_sets

    frame = engineer_features(raw_frame)
    raw, engineered, full = get_feature_sets()
    print(f"Inputs: {len(raw)} raw/context + {len(engineered)} engineered = {len(full)}")
    print(frame[engineered].head(3).to_string(index=False, float_format="{:.4f}".format))
    train, test = split_data(frame)
    for label, subset in (("Train", train), ("Holdout", test)):
        failures = int(subset["Machine_failure"].sum())
        counts = subset["MultiClass_Target"].value_counts().sort_index()
        print(f"{label}: {len(subset):,} rows | {len(subset) - failures:,} negative | {failures:,} failures")
        print("  Multiclass counts (labels 0-5): " + ", ".join(f"{key}={value}" for key, value in counts.items()))
    print("Validation folds are drawn only from the training partition.")


def models_stage():
    heading("Model definitions", "LIVE", "src/models.py")
    from models import get_binary_models, get_multiclass_models

    for task, models in (("Binary", get_binary_models()), ("Multiclass", get_multiclass_models())):
        print(f"{task} ({len(models)}): " + ", ".join(models))
        if "Proposed Stacking Ensemble" in models:
            stack = models["Proposed Stacking Ensemble"]
            bases = ", ".join(type(estimator).__name__ for _, estimator in stack.estimators)
            print(f"Stacking: {bases} -> {type(stack.final_estimator).__name__} (inner CV: {stack.cv})")
    print("Estimators listed before fitting. The research runner supplies its training-derived binary weight.")


def saved_table(filename, *columns):
    path = ROOT / "results" / f"{filename}.csv"
    print(f"Source: {path}")
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))

    def format_value(value):
        try:
            return f"{float(value):.4f}" if "." in value else value
        except ValueError:
            return value

    values = [[format_value(row[column]) for column in columns] for row in rows]
    widths = [max(map(len, cells)) for cells in zip(columns, *values)]
    for row in (columns, *values):
        print("  ".join(cell.ljust(width) for cell, width in zip(row, widths)).rstrip())


def plot_paths(*patterns):
    for pattern in patterns:
        paths = sorted((ROOT / "figures").glob(pattern))
        if not paths:
            raise FileNotFoundError(f"Missing saved plot: {ROOT / 'figures' / pattern}")
        for path in paths:
            print(f"Plot: {path}")


def selection_stage():
    heading("Feature selection", "SAVED RESULTS", "src/feature_selection.py")
    print("Composite ranking on binary training rows (MI, tree Gini and RFECV).")
    saved_table("table_feature_rankings", "Overall_Rank", "Feature", "MI_Score", "Gini_Score",
                "MI_Rank", "Gini_Rank", "RFECV_Rank", "Composite_Score")


def evaluation_stage():
    heading("Evaluation", "SAVED RESULTS", "src/evaluate.py, src/run_all_experiments.py")
    for task, filename in (
        ("Binary", "table1_binary_models_benchmark"),
        ("Multiclass", "table3_multiclass_models_benchmark"),
    ):
        print(f"\n{task} | full 10 features | validation within train (rows in saved order)")
        saved_table(filename, "Model", "CV_F1_Macro_Mean", "CV_F1_Macro_Std")
        print(f"\n{task} | full 10 features | holdout, sorted by macro F1 (LightGBM leads)")
        columns = ["Model", "Test_F1_Macro", "Test_Accuracy"]
        if task == "Binary":
            columns.extend(("Test_Recall", "Test_PR_AUC"))
            print("Test_PR_AUC in the saved file is average precision.")
        saved_table(filename, *columns)
    print("\nMulticlass LightGBM | per-class holdout")
    saved_table("table3_per_class_diagnosis_breakdown", "Failure_Mode", "Support_Test", "F1_Score")
    plot_paths("fig2_*.png", "fig7_*.png")


def ablations_stage():
    heading("Ablations", "SAVED RESULTS", "src/ablations.py, src/run_all_experiments.py")
    print("Binary XGBoost | ranked feature subsets | holdout")
    saved_table("table2_ablation_feature_efficiency", "Feature_Subset", "Num_Features", "Test_F1_Macro",
                "Test_Recall", "Inference_Latency_ms_per_1k")
    print("\nBinary XGBoost | raw vs. engineered inputs | holdout")
    saved_table("table5_ablation_feature_engineering", "Configuration", "Overall_Macro_F1", "Overall_Recall")
    print("\nBinary XGBoost | imbalance strategy, full 10 features | holdout")
    saved_table("table4_ablation_imbalance_strategies", "Imbalance_Strategy", "Macro_F1", "Minority_Recall", "Minority_Precision")
    plot_paths("fig3_*.png")


def explainability_stage():
    heading("Explainability", "SAVED RESULTS", "src/explainability.py, src/run_all_experiments.py")
    print("Source code uses binary XGBoost with 10 features for SHAP, LIME and PDP.")
    print("Mode labels on local plots identify flagged holdout cases. The model predicts binary failure.")
    print(f"Source: {ROOT / 'results' / 'xai_summary.json'}")
    plot_paths("fig4*.png", "fig5_*.png", "fig6_*.png", "lime_explanation_*.png")


def quick_evaluation(path):
    heading("Evaluation", "QUICK DEMO RESULTS", "src/feature_engineering.py, src/evaluate.py")
    frame = load_data(path)
    from sklearn.linear_model import LogisticRegression

    from evaluate import evaluate_model_cv_and_test
    from feature_engineering import engineer_features, get_feature_sets

    train, test = split_data(engineer_features(frame))
    _, _, features = get_feature_sets()
    model = LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42)
    metrics, _, _, _ = evaluate_model_cv_and_test(
        "Logistic Regression", model,
        train[features].to_numpy(), train["Machine_failure"].to_numpy(),
        test[features].to_numpy(), test["Machine_failure"].to_numpy(),
        n_splits=3,
    )
    print("Balanced logistic regression | binary target | full 10 features | live fit")
    print(f"Validation (3 folds within {len(train):,} train rows) | "
          f"macro F1: {metrics['CV_F1_Macro_Mean']:.4f} (SD {metrics['CV_F1_Macro_Std']:.4f})")
    print(f"Holdout ({len(test):,} rows after full training refit) | "
          f"macro F1: {metrics['Test_F1_Macro']:.4f} | recall: {metrics['Test_Recall']:.4f} | "
          f"average precision: {metrics['Test_PR_AUC']:.4f}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("architecture", *STAGES, "all"))
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA,
                        help="Local CSV for live data stages or quick evaluation (default: repository ai4i2020.csv)")
    parser.add_argument("--quick", action="store_true", help="Fit one logistic regression model (evaluation only)")
    args = parser.parse_args(argv)
    if args.quick and args.stage != "evaluation":
        parser.error("--quick requires the evaluation stage")
    path = args.data.expanduser().resolve()
    if args.stage in ("all", "data", "features") or args.quick:
        if not path.is_file():
            parser.error(f"Dataset file does not exist: {path}. Pass --data PATH to a local AI4I CSV.")
    if args.stage == "architecture":
        print(FLOW)
        print(f"Plot: {ROOT / 'figures' / 'fig1_system_architecture.png'}")
        return 0

    actions = {
        "data": lambda: data_stage(path),
        "features": lambda: features_stage(path),
        "selection": selection_stage,
        "models": models_stage,
        "evaluation": (lambda: quick_evaluation(path)) if args.quick else evaluation_stage,
        "ablations": ablations_stage,
        "explainability": explainability_stage,
    }
    failed = False
    for stage in STAGES if args.stage == "all" else (args.stage,):
        try:
            actions[stage]()
        except ModuleNotFoundError as error:
            print(f"ERROR [{stage}]: Missing Python dependency '{error.name}' in {sys.executable}. "
                  "Select an interpreter with the project dependencies.", file=sys.stderr)
            failed = True
        except (OSError, ValueError, KeyError) as error:
            print(f"ERROR [{stage}]: {error}", file=sys.stderr)
            failed = True
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
