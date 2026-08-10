"""
src/preprocess.py
-----------------
Data loading, cleaning, feature engineering, and train/test splitting module for
the Equipment Fault Prediction project using the AI4I 2020 Predictive Maintenance Dataset.
"""

import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split


def load_raw_data(data_path: str = "data/ai4i2020.csv") -> pd.DataFrame:
    """
    Load raw sensor telemetry CSV dataset.
    Handles UTF-8 BOM encoding if present.
    """
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Dataset not found at path: {data_path}")
    
    # Use utf-8-sig to automatically strip BOM character if present
    df = pd.read_csv(data_path, encoding="utf-8-sig")
    
    # Standardize column names (strip whitespace)
    df.columns = [col.strip() for col in df.columns]
    return df


def clean_and_engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean dataset and perform domain-specific feature engineering:
    1. Drop non-predictive identifier columns (UDI, Product ID).
    2. Engineer physics-based sensor features:
       - Temp_Difference: Process Temp [K] - Air Temp [K] (thermal stress)
       - Power_W: Torque [Nm] * Rotational Speed [rpm] * (2*pi/60) (spindle power)
       - Strain_Index: Tool wear [min] * Torque [Nm] (cumulative stress load)
    3. One-Hot Encode categorical 'Type' column (L, M, H quality variants).
    """
    data = df.copy()
    
    # 1. Drop irrelevant identifier columns
    cols_to_drop = ["UDI", "Product ID"]
    data = data.drop(columns=[col for col in cols_to_drop if col in data.columns])
    
    # 2. Feature Engineering
    # Temperature difference (Heat Dissipation / Thermal Gradient)
    if "Process temperature [K]" in data.columns and "Air temperature [K]" in data.columns:
        data["Temp_Difference"] = data["Process temperature [K]"] - data["Air temperature [K]"]
    
    # Mechanical Power delivered to spindle in Watts (Torque * Speed * 2*pi/60)
    if "Torque [Nm]" in data.columns and "Rotational speed [rpm]" in data.columns:
        omega = data["Rotational speed [rpm]"] * (2 * np.pi / 60.0)
        data["Power_W"] = data["Torque [Nm]"] * omega
        
    # Tool Strain Index (Mechanical stress * wear duration)
    if "Tool wear [min]" in data.columns and "Torque [Nm]" in data.columns:
        data["Strain_Index"] = data["Tool wear [min]"] * data["Torque [Nm]"]
        
    # 3. Categorical Encoding for 'Type' (L=Low, M=Medium, H=High)
    if "Type" in data.columns:
        data = pd.get_dummies(data, columns=["Type"], drop_first=False, dtype=int)
        
    return data


def prepare_features_and_target(
    df: pd.DataFrame, target_col: str = "Machine failure"
) -> tuple[pd.DataFrame, pd.Series]:
    """
    Separate feature matrix X and target vector y.
    Excludes sub-failure mode columns (TWF, HDF, PWF, OSF, RNF) to prevent target leakage.
    """
    leakage_cols = ["TWF", "HDF", "PWF", "OSF", "RNF"]
    drop_cols = [col for col in leakage_cols if col in df.columns]
    
    if target_col in df.columns:
        drop_cols.append(target_col)
        
    X = df.drop(columns=drop_cols)
    y = df[target_col]
    
    return X, y


def split_data(
    X: pd.DataFrame, y: pd.Series, test_size: float = 0.20, random_state: int = 42
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    Split data into training and testing sets, stratified by the binary target to maintain
    class distribution imbalance ratio.
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    return X_train, X_test, y_train, y_test


def load_and_preprocess_data(
    data_path: str = "data/ai4i2020.csv", test_size: float = 0.20, random_state: int = 42
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, list[str]]:
    """
    Full preprocessing pipeline wrapper.
    Returns X_train, X_test, y_train, y_test, and feature column names.
    """
    raw_df = load_raw_data(data_path)
    cleaned_df = clean_and_engineer_features(raw_df)
    X, y = prepare_features_and_target(cleaned_df)
    X_train, X_test, y_train, y_test = split_data(X, y, test_size=test_size, random_state=random_state)
    
    feature_names = list(X.columns)
    return X_train, X_test, y_train, y_test, feature_names


if __name__ == "__main__":
    print("--- Running Preprocessing Pipeline ---")
    try:
        X_train, X_test, y_train, y_test, feature_names = load_and_preprocess_data()
        print(f"Dataset successfully processed and split:")
        print(f"  Training Features shape: {X_train.shape}")
        print(f"  Testing Features shape:  {X_test.shape}")
        print(f"  Target class ratio in Train (Failures/Total): {y_train.sum()}/{len(y_train)} ({y_train.mean():.2%})")
        print(f"  Target class ratio in Test  (Failures/Total): {y_test.sum()}/{len(y_test)} ({y_test.mean():.2%})")
        print(f"  Engineered Features list ({len(feature_names)}):")
        for f in feature_names:
            print(f"    - {f}")
    except Exception as e:
        print(f"Error during preprocessing: {e}")
