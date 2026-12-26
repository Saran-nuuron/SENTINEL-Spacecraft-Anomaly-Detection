<div align="center">

# 🛰️ SENTINEL

### Spacecraft Anomaly Detection Using Machine Learning

**Exploring intelligent spacecraft health monitoring through NASA satellite telemetry.**

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Machine Learning](https://img.shields.io/badge/Machine_Learning-FF6F00?style=for-the-badge)
![Scikit Learn](https://img.shields.io/badge/Scikit_Learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-F37626?style=for-the-badge&logo=jupyter&logoColor=white)

![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)
![NASA Data](https://img.shields.io/badge/NASA_Telemetry-0B3D91?style=for-the-badge)
![Status](https://img.shields.io/badge/Status-Completed-2EA44F?style=for-the-badge)

[View Notebook](./SENTINEL.ipynb) •
[Performance Report](./SENTINEL_Performance.csv) •
[Prediction Results](./SENTINEL_Predictions.csv) •
[Visualization](./SENTINEL_Final_Comparison.png)

</div>

---

## 📌 Project Overview

Spacecraft continuously generate telemetry data that reflects the operational behaviour of onboard systems. Identifying unusual patterns within these readings is an important challenge in spacecraft health monitoring.

**SENTINEL** is an exploratory machine learning project that investigates anomaly detection using real telemetry from NASA's Soil Moisture Active Passive (SMAP) satellite.

The project explores how feature engineering, unsupervised learning and model optimization can improve the identification of abnormal sensor behaviour.

Starting with an Isolation Forest baseline, the project progresses through advanced time-series feature engineering, hyperparameter tuning and comparative evaluation of three machine learning algorithms.

---

## 🎯 Project Objectives

- Analyse real-world NASA spacecraft telemetry.
- Identify abnormal sensor behaviour using unsupervised learning.
- Engineer meaningful time-series features.
- Compare multiple anomaly detection algorithms.
- Reduce false alarms while improving anomaly detection.
- Evaluate predictions against expert-labelled anomaly intervals.
- Visualize the performance differences between baseline and optimized models.

---

## 🏆 Key Results

<div align="center">

| Performance Metric | Final Result |
|:---|---:|
| Evaluated Sensor Readings | **8,446** |
| Precision | **99.59%** |
| Recall | **32.22%** |
| F1 Score | **48.69%** |
| Correct Anomalous Detections | **242** |
| False Alarms | **1** |
| False Alarm Reduction | **98.84%** |
| F1 Score Improvement | **+46.33 percentage points** |

</div>

The final Local Outlier Factor model flagged 243 readings, of which 242 fell within the labelled anomaly intervals.

The model achieved high precision while leaving considerable scope for improving recall.

---

## 📊 Final Model Visualization

![SENTINEL Model Comparison](./SENTINEL_Final_Comparison.png)

### Visualization Guide

| Colour | Representation |
|---|---|
| 🔵 Cyan | Original satellite telemetry |
| 🟡 Yellow | NASA ground truth anomaly intervals |
| 🟢 Green | Correctly detected anomalous readings |
| 🔴 Red | False alarms |

The visualization compares both models across identical time steps, highlighting changes in detection behaviour and false alarm frequency.

---

## 🪐 Dataset Information

This project uses the NASA SMAP and MSL anomaly detection dataset released alongside research conducted by NASA Jet Propulsion Laboratory researchers.

| Attribute | Description |
|---|---|
| Data Source | NASA JPL Telemanom Dataset |
| Selected Mission | Soil Moisture Active Passive |
| Mission Abbreviation | SMAP |
| Selected Channel | P-1 |
| Channel Category | Power Telemetry |
| Training Readings | 2,872 |
| Testing Readings | 8,505 |
| Total P-1 Readings | 11,377 |
| Original Input Dimensions | 25 |
| Engineered Features | 10 |
| Labelled Anomaly Intervals | 3 |
| Labelled Anomalous Readings | 751 |
| Data Format | NumPy (.npy) and CSV |

The analysis uses the first column of the selected channel, which contains normalized sensor telemetry. The remaining columns contain encoded spacecraft command information and were excluded from this experiment.

### Dataset Sources

- [NASA SMAP & MSL Dataset — Kaggle](https://www.kaggle.com/datasets/patrickfleith/nasa-anomaly-detection-dataset-smap-msl)
- [Original Telemanom Repository](https://github.com/khundman/telemanom)
- [Ground Truth Anomaly Labels](https://github.com/khundman/telemanom/blob/master/labeled_anomalies.csv)
- [Original Research Paper](https://arxiv.org/abs/1802.04431)

---

## ⚙️ Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| NumPy | Numerical computations and array operations |
| Pandas | Data manipulation and preprocessing |
| Matplotlib | Time-series visualization |
| Seaborn | Statistical visualization |
| Scikit-learn | Machine learning and evaluation |
| Jupyter Notebook | Interactive experimentation |
| Visual Studio Code | Development environment |

---

## 🔬 Machine Learning Concepts

- Unsupervised Machine Learning
- Time-Series Analysis
- Exploratory Data Analysis
- Data Preprocessing
- Feature Selection
- Variance Analysis
- Feature Engineering
- Rolling Window Statistics
- Feature Standardization
- Anomaly Detection
- Novelty Detection
- Hyperparameter Tuning
- Grid Search
- Synthetic Anomaly Injection
- Threshold Calibration
- ROC-AUC Evaluation
- Confusion Matrix
- Comparative Model Analysis

---

## 🏗️ Machine Learning Pipeline

```mermaid
flowchart TD
    A[NASA SMAP Telemetry] --> B[Data Preprocessing]
    B --> C[Channel Selection]
    C --> D[Exploratory Data Analysis]
    D --> E[Feature Engineering]
    E --> F[Training and Validation]
    F --> G[Isolation Forest]
    F --> H[Local Outlier Factor]
    F --> I[One-Class SVM]
    G --> J[Model Comparison]
    H --> J
    I --> J
    J --> K[Selected Model]
    K --> L[Anomaly Prediction]
    L --> M[Ground Truth Evaluation]
    M --> N[Performance Visualization]
```

---

## 🧠 Methodology

### 01. Data Collection and Channel Selection

The initial experiment used the P-4 telemetry channel.

Statistical analysis revealed that its training sensor readings contained zero variance, making the selected feature unsuitable for learning meaningful patterns.

Multiple SMAP telemetry channels were subsequently analysed using statistical measures.

| Property | P-4 Channel | P-1 Channel |
|---|---:|---:|
| Training Readings | 2,609 | 2,872 |
| Unique Sensor Values | 1 | 2,238 |
| Standard Deviation | 0.0000 | 0.4028 |
| Minimum Value | -1.00 | -1.00 |
| Maximum Value | -1.00 | 1.00 |

P-1 was selected because its training data exhibited sufficient variation for further experimentation.

### 02. Exploratory Data Analysis

The exploratory analysis examined several characteristics of satellite sensor behaviour.

- Statistical distributions
- Missing values
- Sensor fluctuations
- Recurring temporal patterns
- Sudden changes in readings
- Rolling averages
- Periods of reduced sensor movement

### 03. Feature Engineering

The project evolved from five baseline features to ten engineered features.

| Feature | Description |
|---|---|
| Sensor | Original normalized sensor reading |
| Rolling Mean | Local average over 20 readings |
| Rolling Standard Deviation | Short-term variability |
| Difference | Change between consecutive readings |
| Deviation | Absolute deviation from the rolling mean |
| Rolling STD 60 | Longer-term variability |
| Rolling Range 60 | Difference between maximum and minimum values |
| Mean Movement 20 | Average absolute movement over 20 readings |
| Mean Movement 60 | Average absolute movement over 60 readings |
| Rolling Median 60 | Robust estimate of local sensor behaviour |

The additional features were designed to capture sustained changes in sensor behaviour and periods of unusually low movement.

All rolling features use current and historical readings.

### 04. Training and Validation

A chronological split was used to preserve the temporal structure of the telemetry data.

| Data Partition | Readings |
|---|---:|
| Original Training Data | 2,872 |
| After Feature Engineering | 2,813 |
| Model Training | 2,191 |
| Separation Gap | 59 |
| Validation | 563 |

A 59-reading separation gap was introduced to prevent overlapping 60-reading feature windows between training and validation.

---

## 🤖 Algorithms Implemented

### 1. Isolation Forest

Isolation Forest detects anomalies through randomized partitioning of the feature space.

Observations that require fewer partitions to isolate receive higher anomaly scores.

**Role:** Baseline model and hyperparameter optimization.

### 2. Local Outlier Factor

Local Outlier Factor compares the local density of an observation with the density of its neighbouring observations.

Readings exhibiting unusual local density can be identified as potential anomalies.

**Role:** Final selected model.

### 3. One-Class Support Vector Machine

One-Class SVM learns a boundary around the distribution of training observations and identifies observations that fall outside the learned region.

**Role:** Alternative anomaly detection model.

---

## 🛠️ Hyperparameter Optimization

A grid search was conducted across 12 Isolation Forest configurations.

| Hyperparameter | Values Explored |
|---|---|
| Number of Estimators | 100, 200 |
| Maximum Samples | 128, 256, 512 |
| Maximum Features | 0.7, 1.0 |
| Random State | 42 |

### Best Isolation Forest Configuration

```python
IsolationForest(
    n_estimators=100,
    max_samples=512,
    max_features=0.7,
    contamination="auto",
    random_state=42,
    n_jobs=-1
)
```

### Synthetic Validation Strategy

The available training and validation data did not contain ground truth anomaly labels.

Three artificial flatline sequences containing 60 readings each were therefore introduced into separate copies of validation data.

The models were evaluated using 180 synthetic readings and their corresponding original readings.

Anomaly thresholds were calibrated using the 99th percentile of anomaly scores on a separate calibration subset.

---

## 📈 Algorithm Comparison

### Synthetic Validation Results

| Algorithm | ROC-AUC | Detection Rate | Original Alert Rate |
|---|---:|---:|---:|
| Isolation Forest | 0.8890 | 27.78% | 0.00% |
| One-Class SVM | 0.9495 | **53.89%** | 0.00% |
| **Local Outlier Factor** | **0.9512** | 53.33% | 0.00% |

Local Outlier Factor achieved the highest synthetic ROC-AUC among the evaluated configurations and was selected for the final experiment.

One-Class SVM achieved a slightly higher synthetic detection rate.

These results describe performance on the synthetic validation experiment. Actual spacecraft anomaly performance was evaluated separately.

### Final Model Configuration

```python
make_pipeline(
    StandardScaler(),
    LocalOutlierFactor(
        n_neighbors=20,
        novelty=True,
        n_jobs=-1
    )
)
```

The final anomaly score threshold was approximately **2.9815**.

---

## 🚀 Final Performance Evaluation

Both model versions were evaluated against the same 8,446 telemetry readings after accounting for the rolling window warm-up period.

### Baseline vs Optimized Model

| Metric | V1 — Isolation Forest | V2 — Local Outlier Factor |
|---|---:|---:|
| Precision | 10.42% | **99.59%** |
| Recall | 1.33% | **32.22%** |
| F1 Score | 2.36% | **48.69%** |
| True Positives | 10 | **242** |
| True Negatives | 7,609 | **7,694** |
| False Positives | 86 | **1** |
| False Negatives | 741 | **509** |

### Performance Improvements

| Improvement | Result |
|---|---:|
| Precision Increase | +89.17 percentage points |
| Recall Increase | +30.89 percentage points |
| F1 Score Increase | +46.33 percentage points |
| False Alarm Reduction | 98.84% |
| Additional Correct Detections | 232 |
| Increase in Correct Detections | 24.2× |

The optimized pipeline combines additional temporal features, a different anomaly detection algorithm and a calibrated decision threshold. The observed improvements reflect the combined pipeline changes.

### Final Confusion Matrix

| Actual / Predicted | Normal | Anomaly |
|---|---:|---:|
| Normal | 7,694 | 1 |
| Anomaly | 509 | 242 |

---

## 📐 Evaluation Metrics

### Precision

Measures the proportion of predicted anomalies that were correctly identified.

$$
Precision = \frac{TP}{TP+FP}
$$

### Recall

Measures the proportion of actual anomalous readings successfully detected.

$$
Recall = \frac{TP}{TP+FN}
$$

### F1 Score

Measures the harmonic mean of precision and recall.

$$
F1 = 2 \times \frac{Precision \times Recall}{Precision+Recall}
$$

Precision, recall and F1 score were prioritized because anomalous readings represent a minority of the evaluated dataset.

---

## 📂 Repository Structure

```text
SENTINEL-Spacecraft-Anomaly-Detection/
│
├── SENTINEL.ipynb
├── SENTINEL_Final_Comparison.png
├── SENTINEL_Performance.csv
├── SENTINEL_Predictions.csv
├── README.md
└── .gitignore
```

| File | Description |
|---|---|
| [SENTINEL.ipynb](./SENTINEL.ipynb) | Complete machine learning implementation |
| [Final Comparison](./SENTINEL_Final_Comparison.png) | High-resolution model comparison visualization |
| [Performance Report](./SENTINEL_Performance.csv) | Evaluation metrics for both models |
| [Predictions](./SENTINEL_Predictions.csv) | Actual labels, predictions and anomaly scores |

---

## 💻 Installation and Execution

### Step 1 — Download the Repository

Download the repository using GitHub's **Code → Download ZIP** option, or clone it using Git.

### Step 2 — Install Dependencies

```bash
python -m pip install numpy pandas matplotlib seaborn scikit-learn jupyterlab ipykernel
```

### Step 3 — Download the Dataset

Download the original dataset from [Kaggle](https://www.kaggle.com/datasets/patrickfleith/nasa-anomaly-detection-dataset-smap-msl).

Extract the archive into a folder named `data` inside the project directory.

The notebook searches recursively for the training and testing directories. Ensure that `labeled_anomalies.csv` is located directly inside the main data directory.

An example dataset structure is shown below.

```text
data/
├── labeled_anomalies.csv
└── data/
    └── data/
        ├── train/
        │   ├── P-1.npy
        │   ├── P-4.npy
        │   └── ...
        └── test/
            ├── P-1.npy
            ├── P-4.npy
            └── ...
```

### Step 4 — Configure File Paths

The notebook was originally developed on Windows.

When running from the repository root, update the local dataset and project directory assignments to use relative paths.

```python
from pathlib import Path

project = Path.cwd()
folder = project / "data"
```

Replace any remaining machine-specific output paths with paths relative to the project directory.

### Step 5 — Launch Jupyter Notebook

```bash
jupyter lab
```

Open `SENTINEL.ipynb` and execute the cells sequentially.

---

## ⚠️ Limitations

- The final experiment focuses on a single SMAP telemetry channel.
- The optimized model achieved high precision, while recall remained at 32.22%.
- A total of 509 anomalous readings remained undetected.
- Synthetic validation focused on flatline anomalies and does not represent every possible spacecraft fault.
- The original P-1 test results informed subsequent feature engineering decisions. The final comparison is therefore an exploratory evaluation.
- Performance metrics are calculated at the individual reading level.
- Generalization to unseen telemetry channels and independent datasets remains unverified.
- Operational spacecraft monitoring would require additional validation and engineering.

---

## 🔮 Future Enhancements

- Expand anomaly detection across multiple SMAP and MSL channels.
- Incorporate encoded spacecraft command information.
- Implement LSTM-based anomaly detection.
- Experiment with temporal autoencoders.
- Explore adaptive anomaly thresholds.
- Evaluate detection delays and event-level recall.
- Perform independent validation on unseen telemetry streams.
- Investigate real-time anomaly detection pipelines.

---

## 🎓 Key Learning Outcomes

This project provided practical experience in the complete machine learning experimentation lifecycle.

- Identifying unsuitable features through variance analysis.
- Working with real-world scientific datasets.
- Understanding time-dependent sensor behaviour.
- Engineering meaningful temporal features.
- Designing chronological validation strategies.
- Comparing unsupervised learning algorithms.
- Evaluating imbalanced anomaly detection problems.
- Interpreting model limitations and performance trade-offs.

---

## 📚 References and Acknowledgements

Special acknowledgement to the NASA Jet Propulsion Laboratory researchers who made the spacecraft telemetry dataset and anomaly labels publicly available.

**Research Paper**

Hundman, K., Constantinou, V., Laporte, C., Colwell, I., & Soderstrom, T. (2018).

*Detecting Spacecraft Anomalies Using LSTMs and Nonparametric Dynamic Thresholding.*

- [Research Paper — arXiv](https://arxiv.org/abs/1802.04431)
- [Telemanom — Original Research Repository](https://github.com/khundman/telemanom)
- [NASA SMAP and MSL Dataset](https://www.kaggle.com/datasets/patrickfleith/nasa-anomaly-detection-dataset-smap-msl)
- [Scikit-learn Documentation](https://scikit-learn.org/)

SENTINEL is an independent educational project developed using publicly available NASA research data. It has no official affiliation with or endorsement from NASA or JPL.

---

## 👨‍💻 Author

### Saranraj V

**B.E. Computer Science and Engineering (Artificial Intelligence and Machine Learning)**

Paavai Engineering College

**Areas of Interest**

- Artificial Intelligence
- Machine Learning
- Data Science
- Data Analytics
- Predictive Modelling
- Scientific Computing

---

<div align="center">

### 🛰️ SENTINEL

**Exploring spacecraft intelligence through machine learning.**

*Turning Data into Decisions, Code into Solutions, and Knowledge into Impact.*

Developed by **Saranraj V**

⭐ If you found this project interesting, consider starring the repository.

</div>
