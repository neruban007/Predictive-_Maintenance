import os
import sys
import pandas as pd
import numpy as np

def load_ai4i_dataset(save_path="data/ai4i2020.csv", *, local_only=False):
    if local_only:
        return pd.read_csv(save_path)

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    if os.path.exists(save_path):
        print(f"Loading cached dataset from {save_path}...")
        df = pd.read_csv(save_path)
        return df

    print("Fetching AI4I 2020 dataset...")
    df = None
    # Method 1: ucimlrepo
    try:
        from ucimlrepo import fetch_ucirepo
        print("Attempting to fetch via ucimlrepo (id=601)...")
        ai4i = fetch_ucirepo(id=601)
        X = ai4i.data.features
        y = ai4i.data.targets
        df = pd.concat([X, y], axis=1)
        print(f"Successfully fetched via ucimlrepo. Shape: {df.shape}")
    except Exception as e:
        print(f"ucimlrepo fetch failed: {e}")

    # Method 2: Direct URL from UCI archive or GitHub mirror
    if df is None or len(df) == 0:
        urls = [
            "https://archive.ics.uci.edu/static/public/601/ai4i+2020+predictive+maintenance+dataset.zip",
            "https://raw.githubusercontent.com/marshald/Predictive-Maintenance-using-LSTM-and-XGBoost/master/ai4i2020.csv",
            "https://raw.githubusercontent.com/jbrownlee/Datasets/master/ai4i2020.csv",
            "https://raw.githubusercontent.com/npradaschnor/Pistachio-Predictive-Maintenance/main/ai4i2020.csv",
            "https://raw.githubusercontent.com/sharmaroshan/Predictive-Maintenance/master/ai4i2020.csv"
        ]
        import requests
        import zipfile
        import io

        for url in urls:
            try:
                print(f"Trying URL: {url}...")
                resp = requests.get(url, timeout=15)
                if resp.status_code == 200:
                    if url.endswith(".zip"):
                        z = zipfile.ZipFile(io.BytesIO(resp.content))
                        for filename in z.namelist():
                            if filename.endswith(".csv"):
                                df = pd.read_csv(z.open(filename))
                                print(f"Successfully extracted {filename} from zip. Shape: {df.shape}")
                                break
                    else:
                        df = pd.read_csv(io.StringIO(resp.text))
                        print(f"Successfully downloaded CSV. Shape: {df.shape}")
                    if df is not None and len(df) >= 10000:
                        break
            except Exception as e:
                print(f"Failed loading from {url}: {e}")

    if df is None or len(df) == 0:
        raise RuntimeError("Could not download AI4I 2020 dataset from any source!")

    df.to_csv(save_path, index=False)
    print(f"Dataset successfully saved to {save_path}. Shape: {df.shape}")
    print("Columns:", list(df.columns))
    return df

if __name__ == "__main__":
    df = load_ai4i_dataset()
    print("\nDataset Info Summary:")
    print(df.info())
    print("\nFirst 5 rows:")
    print(df.head())
    print("\nFailure breakdown:")
    if 'Machine failure' in df.columns:
        print(df['Machine failure'].value_counts())
