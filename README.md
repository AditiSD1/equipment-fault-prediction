# Equipment Fault Prediction using Machine Learning

[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?style=flat&logo=python&logoColor=white)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3%2B-F7931E?style=flat&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![Pandas](https://img.shields.io/badge/Pandas-2.0%2B-150458?style=flat&logo=pandas&logoColor=white)](https://pandas.pydata.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

An end-to-end Machine Learning solution designed for **predictive maintenance** and **early fault detection** in industrial and defence machinery. By continuously monitoring sensor telemetry (air/process temperatures, rotational speed, torque, and tool wear), this system predicts imminent equipment failures before catastrophic breakdowns occur—enabling proactive maintenance scheduling, minimizing unplanned operational downtime, and extending machinery lifespan.

---

## 📌 Project Overview & Industrial Context

In modern manufacturing and industrial operations, equipment failures lead to costly production halts, safety hazards, and expensive emergency repairs. Traditional maintenance strategies rely either on reactive repairs (fixing machine after failure) or scheduled maintenance (servicing equipment at fixed time intervals regardless of health state). 

**Predictive Maintenance (PdM)** leverages real-time sensor telemetry and machine learning algorithms to evaluate machine degradation state and predict failures in advance. This project implements a complete, production-grade Machine Learning pipeline on the **AI4I 2020 Predictive Maintenance Dataset**, transforming raw sensor telemetry into actionable risk predictions.

---

## 📊 Dataset Description

The project uses the **AI4I 2020 Predictive Maintenance Dataset** sourced from the [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset).

* **Dataset Size**: 10,000 observations of simulated milling machine operations.
* **Target Variable**: `Machine failure` (Binary: `0` = No Failure, `1` = Machine Failure).
* **Failure Class Imbalance**: ~3.39% failures (339 failure records) vs ~96.61% normal operations (9,661 records).
* **Sub-Failure Causes**:
  * `TWF` (Tool Wear Failure): Tool wears beyond safety limit (between 198 and 243 min).
  * `HDF` (Heat Dissipation Failure): Temperature difference < 8.6 K and rotational speed < 1380 rpm.
  * `PWF` (Power Failure): Power consumption (Torque × Speed) < 3,500 W or > 9,000 W.
  * `OSF` (Overstrain Failure): Product strain (Tool wear × Torque) exceeds threshold.
  * `RNF` (Random Failure): Uncorrelated random electrical/mechanical failure (0.1% chance).

### Feature Columns
| Column Name | Type | Description |
| :--- | :--- | :--- |
| `UDI` | Numeric | Unique Identifier (Dropped during preprocessing) |
| `Product ID` | String | Variant ID (Dropped during preprocessing) |
| `Type` | Categorical | Machine Quality Variant (`L` = Low, `M` = Medium, `H` = High) |
| `Air temperature [K]` | Continuous | Ambient environment temperature in Kelvin |
| `Process temperature [K]` | Continuous | Machine process operating temperature in Kelvin |
| `Rotational speed [rpm]` | Continuous | Spindle rotation speed in revolutions per minute |
| `Torque [Nm]` | Continuous | Torque applied to tool spindle in Newton-meters |
| `Tool wear [min]` | Continuous | Cumulative operation time of cutting tool in minutes |
| **`Temp_Difference`** | *Engineered* | Process Temperature − Air Temperature (Thermal gradient) |
| **`Power_W`** | *Engineered* | Torque × Speed × \(\frac{2\pi}{60}\) (Spindle Mechanical Power in Watts) |
| **`Strain_Index`** | *Engineered* | Tool Wear × Torque (Cumulative stress load index) |

---

## 📁 Repository Structure

```
equipment_fault_prediction/
├── data/
│   └── ai4i2020.csv              # Raw AI4I 2020 Predictive Maintenance Dataset
├── notebooks/
│   └── eda.ipynb                 # Jupyter Notebook for Exploratory Data Analysis
├── src/
│   ├── __init__.py
│   ├── preprocess.py             # Data loading, cleaning, feature engineering, and splitting
│   ├── train_model.py            # Model training pipelines & cross-validation
│   └── evaluate.py               # Model evaluation & figure generation
├── models/                       # Saved trained model artifacts (.joblib)
│   ├── logistic_regression.joblib
│   ├── random_forest.joblib
│   └── metadata.joblib
├── reports/
│   └── figures/                  # Generated evaluation plots for documentation
│       ├── confusion_matrix.png
│       ├── roc_curve.png
│       └── feature_importance.png
├── .gitignore
├── requirements.txt              # Project Python dependencies
└── README.md                     # Technical overview & workflow guide
```

---

## ⚡ How to Run the Project

### 1. Prerequisites & Virtual Environment Setup

Ensure Python 3.10+ is installed on your machine.

```bash
# Clone the repository
git clone https://github.com/your-username/equipment_fault_prediction.git
cd equipment_fault_prediction

# Create a virtual environment
python -m venv venv

# Activate virtual environment
# On Windows PowerShell:
.\venv\Scripts\Activate.ps1
# On Linux/macOS:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Preprocess Data & Engineer Features

Run the preprocessing script to clean sensor data, engineer physical features (`Temp_Difference`, `Power_W`, `Strain_Index`), and create stratified train/test splits:

```bash
python src/preprocess.py
```

### 3. Train Machine Learning Models

Train both **Logistic Regression (Baseline)** and **Random Forest Classifier (Main Model)** using scikit-learn Pipelines, perform 5-fold Stratified Cross-Validation, and save model binaries to `models/`:

```bash
python src/train_model.py
```

### 4. Evaluate Models & Generate Visual Reports

Evaluate holdout test set performance, print classification reports, and export evaluation charts (`confusion_matrix.png`, `roc_curve.png`, `feature_importance.png`) to `reports/figures/`:

```bash
python src/evaluate.py
```

### 5. Launch Exploratory Data Analysis Notebook

To interactively explore sensor distributions and telemetry correlations:

```bash
jupyter notebook notebooks/eda.ipynb
```

---

## 📈 Model Performance & Results

Models were evaluated on a 20% holdout test set (2,000 samples). Because machine failures represent only **3.39%** of the dataset, traditional accuracy can be deceptive (a dummy model predicting 0 for all samples yields 96.6% accuracy but catches 0 failures). Therefore, evaluation prioritizes **Recall**, **F1-Score**, and **ROC-AUC**.

### Model Comparison Table

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression (Baseline)** | 85.80% | 17.86% | **88.24%** | 0.2970 | 0.9385 |
| **Random Forest (Main Model)** | **99.05%** | **90.16%** | 80.88% | **0.8527** | **0.9687** |

> **Key Takeaway**: Random Forest achieves an outstanding **ROC-AUC of 0.9687** and **F1-Score of 0.8527**, striking an exceptional operational balance between detecting machine failures early (80.88% Recall) and maintaining very low false alarms (90.16% Precision). Meanwhile, Logistic Regression serves as a high-recall baseline (88.24% Recall).


---

## 🛠️ Visualizations & Key Findings

### 1. Confusion Matrix (Random Forest)
The confusion matrix below demonstrates performance on the holdout test set:

![Confusion Matrix](reports/figures/confusion_matrix.png)

### 2. Receiver Operating Characteristic (ROC) Curve
Multi-model ROC curve comparing non-linear Random Forest against linear Logistic Regression baseline:

![ROC Curve](reports/figures/roc_curve.png)

### 3. Key Indicators of Equipment Health (Feature Importance)
Random Forest Gini feature importances highlighting top telemetry drivers of machinery breakdown:

![Feature Importance](reports/figures/feature_importance.png)

---

## 🧠 Key Technical Insights (For ML Learners & Reviewers)

### Why Emphasize Recall and F1-Score over Raw Accuracy?
1. **Asymmetric Industrial Costs**: 
   * **False Negative (Missed Failure)**: Machine fails unexpectedly during operation → leads to damaged components, assembly line stoppage, lost revenue, and safety hazards. Cost: **High ($$$)**.
   * **False Positive (False Alarm)**: Maintenance team performs an inspection on a functional machine. Cost: **Low ($)**.
2. **Class Imbalance Handling**:
   * We utilized `class_weight='balanced_subsample'` inside the Random Forest pipeline to penalize misclassification of the rare minority class (failures) proportionally to their inverse frequency.

### Physics-Based Feature Engineering Impact
Standard ML models often struggle with complex sensor relationships if given raw readings in isolation. Adding domain features significantly improved predictive power:
* `Power_W` directly identifies **Power Failures (PWF)** where mechanical overload exceeds physical spindle constraints.
* `Strain_Index` directly identifies **Overstrain Failures (OSF)** caused by high torque on worn cutting tools.
* `Temp_Difference` identifies **Heat Dissipation Failures (HDF)** caused by insufficient cooling airflow relative to operating temperatures.

---

## 📜 License & Acknowledgments

* **License**: MIT License
* **Dataset Attribution**: Stephan Matzka, *AI4I 2020 Predictive Maintenance Dataset*, UCI Machine Learning Repository / Kaggle, 2020.