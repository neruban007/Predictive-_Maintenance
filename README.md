# Predictive-_Maintenance

Predictive maintenance experiments on the AI4I 2020 dataset, with a staged terminal demo and a read-only dashboard for the saved results.

## Dashboard

From the project root in PowerShell, create the environment if needed, install the dashboard dependencies, and start Streamlit.

```powershell
python -m venv src/.venv
& '.\src\.venv\Scripts\python.exe' -m pip install streamlit pandas
& '.\src\.venv\Scripts\python.exe' -m streamlit run src/dashboard.py --server.address 127.0.0.1
```

The dashboard uses the local dataset and saved artifacts in `results/` and `figures/`.

## Terminal demo

```powershell
python -B src/demo.py --help
python -B src/demo.py architecture
python -B src/demo.py evaluation
```

The evaluation stage displays saved validation and holdout scores. Use a Python environment with the research dependencies to run the live stages.
