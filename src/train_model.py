"""
src/train_model.py
------------------
Model training module for Equipment Fault Prediction.
Trains Logistic Regression (baseline) and Random Forest Classifier (main model)
using scikit-learn Pipelines, handles class imbalance, performs cross-validation,
and saves the trained models to disk.
"""

import os
import sys

# Ensure parent directory is in sys.path when script is executed directly
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import joblib
import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_validate

try:
    from src.preprocess import load_and_preprocess_data
except ModuleNotFoundError:
    from preprocess import load_and_preprocess_data



def build_logistic_regression_pipeline() -> Pipeline:
    """
    Build scikit-learn Pipeline for Logistic Regression with Feature Scaling
    and balanced class weights to address target imbalance.
    """
    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(
            class_weight="balanced",
            max_iter=1000,
            random_state=42,
            solver="liblinear"
        ))
    ])
    return pipeline


def build_random_forest_pipeline() -> Pipeline:
    """
    Build scikit-learn Pipeline for Random Forest Classifier.
    Random Forest handles non-linear relationships, feature interactions, and heavy imbalance
    using balanced subsampling.
    """
    pipeline = Pipeline([
        ("scaler", StandardScaler()),  # Scaler included for uniform pipeline structure
        ("classifier", RandomForestClassifier(
            n_estimators=150,
            max_depth=12,
            class_weight="balanced_subsample",
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1
        ))
    ])
    return pipeline


def evaluate_with_cross_validation(pipeline: Pipeline, X: pd.DataFrame, y: pd.Series, cv_folds: int = 5) -> dict:
    """
    Evaluate pipeline performance using Stratified K-Fold Cross-Validation.
    Returns mean and standard deviation for Precision, Recall, F1, and ROC-AUC.
    """
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)
    scoring = ["accuracy", "precision", "recall", "f1", "roc_auc"]
    
    scores = cross_validate(pipeline, X, y, cv=cv, scoring=scoring, return_train_score=False)
    
    summary = {
        "Accuracy_Mean": float(np.mean(scores["test_accuracy"])),
        "Accuracy_Std": float(np.std(scores["test_accuracy"])),
        "Precision_Mean": float(np.mean(scores["test_precision"])),
        "Recall_Mean": float(np.mean(scores["test_recall"])),
        "F1_Mean": float(np.mean(scores["test_f1"])),
        "ROC_AUC_Mean": float(np.mean(scores["test_roc_auc"])),
    }
    return summary


def train_and_save_models(data_path: str = "data/ai4i2020.csv", models_dir: str = "models") -> dict:
    """
    Load preprocessed data, train models, perform cross-validation, save model artifacts,
    and return trained models along with evaluation metadata.
    """
    os.makedirs(models_dir, exist_ok=True)
    
    print("Loading and preprocessing data...")
    X_train, X_test, y_train, y_test, feature_names = load_and_preprocess_data(data_path=data_path)
    
    models = {
        "Logistic Regression": build_logistic_regression_pipeline(),
        "Random Forest": build_random_forest_pipeline()
    }
    
    results = {}
    
    for name, pipeline in models.items():
        print(f"\n--- Training & Cross-Validating: {name} ---")
        
        # Cross-validation on training set
        cv_results = evaluate_with_cross_validation(pipeline, X_train, y_train)
        print(f"5-Fold CV Results for {name}:")
        print(f"  Accuracy:  {cv_results['Accuracy_Mean']:.4f} (±{cv_results['Accuracy_Std']:.4f})")
        print(f"  Precision: {cv_results['Precision_Mean']:.4f}")
        print(f"  Recall:    {cv_results['Recall_Mean']:.4f}")
        print(f"  F1-Score:  {cv_results['F1_Mean']:.4f}")
        print(f"  ROC-AUC:   {cv_results['ROC_AUC_Mean']:.4f}")
        
        # Fit model on full training set
        pipeline.fit(X_train, y_train)
        
        # Save trained pipeline artifact
        file_name = name.lower().replace(" ", "_") + ".joblib"
        model_path = os.path.join(models_dir, file_name)
        joblib.dump(pipeline, model_path)
        print(f"Saved trained pipeline to: {model_path}")
        
        results[name] = {
            "pipeline": pipeline,
            "model_path": model_path,
            "cv_results": cv_results
        }
        
    # Also save metadata/feature list for future inference reference
    metadata = {
        "feature_names": feature_names,
        "num_features": len(feature_names)
    }
    joblib.dump(metadata, os.path.join(models_dir, "metadata.joblib"))
    
    return results


if __name__ == "__main__":
    train_and_save_models()
