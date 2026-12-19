# System Behavior Anomaly Detector

## 1. Project Overview

This project implements a machine-learning system that detects unusual system behavior using the Isolation Forest algorithm.

The system learns patterns from normal system activity and identifies observations that differ significantly from those patterns. It uses an unsupervised learning approach, meaning the model does not require labeled anomalies during training.

## 2. Features

The system analyzes six numerical features:

- CPU usage
- Memory usage
- Network data sent
- Network data received
- Disk read activity
- Disk write activity

It can:
- Generate and analyze system behavior data.
- Train an Isolation Forest model using normal observations.
- Detect unusual system behavior.
- Calculate anomaly scores.
- Evaluate model performance.
- Save predictions and results.
- Visualize actual labels and model predictions.

## 3. Algorithm

The project uses **Isolation Forest**, an unsupervised machine-learning algorithm designed for anomaly detection.

It works by randomly selecting features and splitting observations. Unusual observations are generally isolated using fewer splits than normal observations.

The model uses the following parameters:

- `n_estimators = 100`: Number of isolation trees.
- `max_samples = "auto"`: Number of samples used to build each tree.
- `contamination = 0.01`: Expected proportion of anomalies used to determine the classification threshold.
- `random_state = 42`: Ensures reproducible results.

## 4. Technologies Used

- Python
- NumPy
- Pandas
- Matplotlib
- Scikit-learn
- Jupyter Notebook

## 5. Project Structure

```text
Task11-Anomaly-Detector/
│
├── data/
│   └── system_behavior.csv
│
├── notebooks/
│   └── anomaly_detection.ipynb
│
├── src/
│   └── anomaly_detector.py
│
├── results/
│   ├── actual_vs_predicted.png
│   ├── anomaly_scores.png
│   └── predictions.csv
│
├── report/
│   └── technical_report.md
│
└── README.md
```

## 6. Installation

Clone the repository:

```bash
git clone YOUR_REPOSITORY_URL
cd Task11-Anomaly-Detector
```

Install the required libraries:

```bash
pip install numpy pandas matplotlib scikit-learn jupyter
```

## 7. Running the Project

Run the main implementation:

```bash
python src/anomaly_detector.py
```

To explore the experiments and visualizations, open the Jupyter Notebook:

```bash
jupyter notebook
```

## 8. Experiments and Findings

Two main experiments were conducted:

**Experiment 1: Contamination Comparison**

The model was tested with contamination values of 0.01, 0.05, and 0.10. Lower contamination produced fewer false positives on the generated dataset while detecting all 50 extreme anomalies.

**Experiment 2: Difficult Anomalies**

The model was tested with 50 observations generated using the same feature distributions as normal observations. It failed to detect these anomalies, demonstrating that the selected features may not contain enough information to distinguish every unusual situation.

## 9. Limitations

- The dataset is synthetically generated and may not fully represent real computer systems.
- The model may incorrectly flag legitimate unusual activities.
- Anomalies that closely resemble normal behavior can be difficult to detect.
- Detection quality depends on the features and data used for training.

## 10. Conclusion

This project demonstrates how unsupervised machine learning can identify unusual system behavior without requiring labeled anomalies during training.

The experiments also demonstrate the importance of feature selection, parameter tuning, evaluation, and failure analysis when developing an anomaly detection system.