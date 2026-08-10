"""
src/evaluate.py
---------------
Model evaluation and visualization module for Equipment Fault Prediction.
Evaluates trained models on holdout test set, calculates classification metrics
(Accuracy, Precision, Recall, F1-Score, ROC-AUC), generates visual plots
(Confusion Matrix, ROC Curve, Feature Importance), and saves figures to reports/figures/.
"""

import os
import sys

# Ensure parent directory is in sys.path when script is executed directly
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_curve,
    auc,
    precision_recall_curve,
    f1_score,
    recall_score,
    precision_score,
    accuracy_score,
    roc_auc_score,
)

try:
    from src.preprocess import load_and_preprocess_data
except ModuleNotFoundError:
    from preprocess import load_and_preprocess_data



def evaluate_models(
    data_path: str = "data/ai4i2020.csv",
    models_dir: str = "models",
    output_figures_dir: str = "reports/figures"
) -> pd.DataFrame:
    """
    Load holdout test set and saved model pipelines, calculate performance metrics,
    generate charts, and save output figures for documentation.
    """
    os.makedirs(output_figures_dir, exist_ok=True)
    
    # Set modern plotting style
    sns.set_theme(style="whitegrid", palette="muted")
    plt.rcParams.update({"font.size": 11, "figure.autolayout": True})
    
    # 1. Load Preprocessed Holdout Test Data
    X_train, X_test, y_train, y_test, feature_names = load_and_preprocess_data(data_path=data_path)
    
    # 2. Discover saved joblib models
    model_files = {
        "Logistic Regression": os.path.join(models_dir, "logistic_regression.joblib"),
        "Random Forest": os.path.join(models_dir, "random_forest.joblib")
    }
    
    metrics_summary = []
    trained_pipelines = {}
    y_probs = {}
    y_preds = {}
    
    for name, path in model_files.items():
        if not os.path.exists(path):
            print(f"Warning: Model file not found at {path}. Run src/train_model.py first.")
            continue
            
        pipeline = joblib.load(path)
        trained_pipelines[name] = pipeline
        
        # Predict class probabilities and labels
        if hasattr(pipeline, "predict_proba"):
            probs = pipeline.predict_proba(X_test)[:, 1]
        else:
            probs = pipeline.decision_function(X_test)
            
        preds = pipeline.predict(X_test)
        
        y_probs[name] = probs
        y_preds[name] = preds
        
        acc = accuracy_score(y_test, preds)
        prec = precision_score(y_test, preds, zero_division=0)
        rec = recall_score(y_test, preds, zero_division=0)
        f1 = f1_score(y_test, preds, zero_division=0)
        roc_auc = roc_auc_score(y_test, probs)
        
        metrics_summary.append({
            "Model": name,
            "Accuracy": acc,
            "Precision": prec,
            "Recall": rec,
            "F1-Score": f1,
            "ROC-AUC": roc_auc
        })
        
        print(f"\n================ Classification Report: {name} ================")
        print(classification_report(y_test, preds, target_names=["No Failure (0)", "Machine Failure (1)"]))
        
    metrics_df = pd.DataFrame(metrics_summary)
    print("\n================ Model Comparison Summary ================")
    print(metrics_df.to_string(index=False))
    
    # 3. Generate & Save Confusion Matrix Heatmap (Best Model: Random Forest)
    best_model_name = "Random Forest" if "Random Forest" in trained_pipelines else list(trained_pipelines.keys())[0]
    best_preds = y_preds[best_model_name]
    
    cm = confusion_matrix(y_test, best_preds)
    
    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        xticklabels=["No Failure (0)", "Failure (1)"],
        yticklabels=["No Failure (0)", "Failure (1)"],
        ax=ax,
        annot_kws={"size": 14, "weight": "bold"}
    )
    ax.set_title(f"Confusion Matrix — {best_model_name}", fontsize=14, pad=12, fontweight="bold")
    ax.set_xlabel("Predicted Class", fontsize=12, labelpad=8)
    ax.set_ylabel("Actual Class", fontsize=12, labelpad=8)
    
    cm_path = os.path.join(output_figures_dir, "confusion_matrix.png")
    plt.savefig(cm_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"\nSaved Confusion Matrix to: {cm_path}")
    
    # 4. Generate & Save Multi-Model ROC Curve
    fig, ax = plt.subplots(figsize=(8, 6))
    colors = {"Logistic Regression": "#1f77b4", "Random Forest": "#2ca02c"}
    
    for name, probs in y_probs.items():
        fpr, tpr, _ = roc_curve(y_test, probs)
        score = roc_auc_score(y_test, probs)
        ax.plot(fpr, tpr, label=f"{name} (AUC = {score:.3f})", color=colors.get(name, None), linewidth=2.5)
        
    ax.plot([0, 1], [0, 1], "k--", label="Random Chance Baseline (AUC = 0.500)", alpha=0.7)
    ax.set_xlabel("False Positive Rate (1 - Specificity)", fontsize=12)
    ax.set_ylabel("True Positive Rate (Recall)", fontsize=12)
    ax.set_title("Receiver Operating Characteristic (ROC) Curve", fontsize=14, fontweight="bold", pad=12)
    ax.legend(loc="lower right", fontsize=11, frameon=True)
    ax.set_xlim([-0.02, 1.02])
    ax.set_ylim([-0.02, 1.02])
    
    roc_path = os.path.join(output_figures_dir, "roc_curve.png")
    plt.savefig(roc_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved ROC Curve to: {roc_path}")
    
    # 5. Feature Importance Chart (Random Forest Classifier)
    if "Random Forest" in trained_pipelines:
        rf_pipeline = trained_pipelines["Random Forest"]
        rf_classifier = rf_pipeline.named_steps["classifier"]
        
        importances = rf_classifier.feature_importances_
        feature_imp_df = pd.DataFrame({
            "Feature": feature_names,
            "Importance": importances
        }).sort_values(by="Importance", ascending=False)
        
        print("\n================ Top Feature Importances (Random Forest) ================")
        print(feature_imp_df.to_string(index=False))
        
        fig, ax = plt.subplots(figsize=(10, 6))
        sns.barplot(
            data=feature_imp_df,
            x="Importance",
            y="Feature",
            hue="Feature",
            legend=False,
            palette="viridis",
            ax=ax
        )
        ax.set_title("Key Indicators of Equipment Health (Random Forest Feature Importance)", fontsize=13, fontweight="bold", pad=12)
        ax.set_xlabel("Gini Importance Score", fontsize=12)
        ax.set_ylabel("Sensor Reading / Feature", fontsize=12)
        
        # Annotate values on bars
        for p in ax.patches:
            width = p.get_width()
            ax.annotate(
                f"{width:.3f}",
                (width + 0.005, p.get_y() + p.get_height() / 2.0),
                ha="left",
                va="center",
                fontsize=10,
                color="black"
            )
            
        feat_path = os.path.join(output_figures_dir, "feature_importance.png")
        plt.savefig(feat_path, dpi=300, bbox_inches="tight")
        plt.close()
        print(f"Saved Feature Importance Chart to: {feat_path}")
        
    return metrics_df


if __name__ == "__main__":
    evaluate_models()
