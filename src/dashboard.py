"""Read-only Streamlit dashboard for the AI4I predictive maintenance demo."""

from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "ai4i2020.csv"
BENCHMARK = ROOT / "results" / "table1_binary_models_benchmark.csv"
SUBSETS = ROOT / "results" / "table2_ablation_feature_efficiency.csv"
SHAP_PLOT = ROOT / "figures" / "fig4a_shap_global_bar.png"


def read_csv(path, columns):
    try:
        return pd.read_csv(path, usecols=columns).loc[:, columns]
    except FileNotFoundError:
        st.warning(f"Missing file. Expected path: `{path}`")
    except (OSError, ValueError) as error:
        st.warning(f"Could not read `{path}`. {error}")
    return None


def overview():
    st.header("Overview")
    data = read_csv(DATA, ["Machine failure"])
    if data is None:
        return

    labels = data["Machine failure"]
    if labels.empty or not labels.isin([0, 1]).all():
        st.warning(f"Expected at least one row and binary failure labels in `{DATA}`.")
        return

    total = len(labels)
    failures = int(labels.eq(1).sum())
    records, failed, rate = st.columns(3)
    records.metric("Total records", f"{total:,}")
    failed.metric("Failure records", f"{failures:,}")
    rate.metric("Failure rate", f"{failures / total:.2%}")

    counts = pd.DataFrame(
        {"Machine status": ["No failure", "Failure"], "Records": [total - failures, failures]}
    )
    st.bar_chart(counts, x="Machine status", y="Records", horizontal=True, height=160)
    st.caption("Source: ai4i2020.csv · Binary machine failure label")


def architecture():
    st.header("Architecture")
    st.markdown(
        "Sensor data → Feature engineering → Train/test split → "
        "Model training and cross-validation → Holdout testing → Explanations"
    )
    st.caption(
        "The stratified split reserves 20% for holdout testing. "
        "All five validation folds come only from the 80% training partition. "
        "Each benchmark model is refit on the full training partition before holdout scoring."
    )


def model_results():
    st.header("Saved research results")
    st.caption("Binary failure detection · All 10 features · Saved benchmark")
    models = read_csv(BENCHMARK, ["Model", "CV_F1_Macro_Mean", "Test_F1_Macro"])
    if models is None:
        return
    if models.empty:
        st.warning(f"No model rows in `{BENCHMARK}`.")
        return

    names = {
        "CV_F1_Macro_Mean": "Cross-validation macro-F1 (mean)",
        "Test_F1_Macro": "Holdout macro-F1",
    }
    choice = st.selectbox("Focus model", models["Model"].tolist())
    comparison = models.rename(columns=names)
    selected = comparison.loc[comparison["Model"].eq(choice), list(names.values())].iloc[0]
    st.caption(
        f"{choice} · CV mean **{selected.iloc[0]:.4f}** · Holdout **{selected.iloc[1]:.4f}**"
    )
    st.dataframe(
        comparison,
        hide_index=True,
        column_config={name: st.column_config.NumberColumn(format="%.4f") for name in names.values()},
    )
    st.caption(f"Source: results/{BENCHMARK.name}")


def feature_efficiency_and_explainability():
    st.header("Feature efficiency and explainability")
    subset_panel, shap_panel = st.columns(2, gap="large")
    with subset_panel:
        st.subheader("XGBoost feature subsets")
        st.caption("Saved binary holdout comparison")
        subsets = read_csv(
            SUBSETS, ["Feature_Subset", "Num_Features", "Test_F1_Macro", "Inference_Latency_ms_per_1k"]
        )
        if subsets is not None:
            table = subsets.rename(
                columns={
                    "Feature_Subset": "Subset",
                    "Num_Features": "Features",
                    "Test_F1_Macro": "Holdout macro-F1",
                    "Inference_Latency_ms_per_1k": "Latency (ms/1k)",
                }
            )
            st.dataframe(
                table,
                hide_index=True,
                column_config={
                    "Holdout macro-F1": st.column_config.NumberColumn(format="%.4f"),
                    "Latency (ms/1k)": st.column_config.NumberColumn(format="%.2f"),
                },
            )
            st.caption(f"Source: results/{SUBSETS.name}")
        st.write("Fewer features can reduce input-processing work when the resulting detection performance is acceptable.")

    with shap_panel:
        st.subheader("XGBoost · Global SHAP")
        try:
            image = SHAP_PLOT.read_bytes()
        except OSError:
            st.warning(f"Could not load the saved SHAP plot. Expected path: `{SHAP_PLOT}`")
        else:
            st.image(image, caption="Saved mean absolute SHAP values · Binary XGBoost · Full 10 features")
            st.caption(f"Source: figures/{SHAP_PLOT.name}")


def main():
    st.set_page_config(page_title="Predictive Maintenance", layout="wide")
    st.title("Predictive Maintenance")
    st.caption("AI4I 2020 · Dataset overview, validation workflow, and saved results")
    overview()
    architecture()
    model_results()
    feature_efficiency_and_explainability()


if __name__ == "__main__":
    main()
