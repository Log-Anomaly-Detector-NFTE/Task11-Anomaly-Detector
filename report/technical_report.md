# Technical Report: System Behavior Anomaly Detector Using Isolation Forest

## 1. Introduction

Anomaly detection is a machine-learning technique used to identify observations that differ significantly from normal patterns. It is useful in monitoring computer systems because unusual CPU usage, memory consumption, network activity, or disk operations may indicate system problems or suspicious activities.

The objective of this project is to develop a system that learns normal system behavior and identifies unusual observations using an unsupervised machine-learning algorithm.

The project uses the Isolation Forest algorithm to detect anomalies in a synthetic system-behavior dataset.

## 2. Dataset Description

A synthetic dataset was created to represent computer system behavior. It contains 1,050 observations, consisting of 1,000 normal observations and 50 extreme anomalies.

Six numerical features were selected:

1. **CPU Usage:** Percentage of CPU resources being used.
2. **Memory Usage:** Percentage of memory resources being used.
3. **Network Sent:** Amount of data sent through the network.
4. **Network Received:** Amount of data received through the network.
5. **Disk Read:** Amount of data read from storage.
6. **Disk Write:** Amount of data written to storage.

A label column was also included:
- 0 represents normal behavior.
- 1 represents anomalous behavior.

Normal observations were generated using normal distributions, while extreme anomalies were generated using significantly higher values for the system measurements.

The dataset was shuffled before being saved as a CSV file.

## 3. Data Preparation and Exploration

The dataset was loaded using Pandas and examined to understand its structure and quality.

The following checks were performed:
- Dataset dimensions and data types.
- Descriptive statistics.
- Missing-value detection.
- Duplicate-row detection.
- Histograms and boxplots.
- Correlation analysis.

No missing values or duplicate rows were found.

The six numerical features were selected as model inputs. The label column was kept separate for evaluating the model.

The normal observations were divided into training and testing sets. Eighty percent of the normal observations were used for training, while the remaining twenty percent were reserved for testing.

The model was trained only on normal observations so that it could learn normal behavior without being given examples of anomalies.

## 4. Algorithm Selection: Isolation Forest

Isolation Forest was selected because it is specifically designed for anomaly detection and does not require labeled anomalies during training.

The algorithm works by randomly selecting features and splitting observations into smaller groups. Anomalies are generally easier to isolate because they tend to have unusual feature values and require fewer splits.

The algorithm uses the number of splits needed to isolate an observation to determine how unusual it is.

The following parameters were used:

- `n_estimators = 100`: Builds 100 isolation trees.
- `max_samples = "auto"`: Uses the algorithm's automatic sample-size selection.
- `contamination = 0.01`: Sets the expected proportion of anomalies for determining the prediction threshold.
- `random_state = 42`: Makes the experiment reproducible.

The model returns:
- `1` for normal observations.
- `-1` for anomalous observations.

These predictions were converted into 0 for normal and 1 for anomalous observations.

## 5. Model Evaluation

The model was evaluated using a test dataset containing 200 normal observations and 50 extreme anomalies.

The following evaluation measures were used:

- **Accuracy:** The proportion of all observations classified correctly.
- **Precision:** The proportion of predicted anomalies that were actually anomalous.
- **Recall:** The proportion of actual anomalies successfully detected.
- **F1-score:** A measure combining precision and recall.

### Initial Model Evaluation

The initial model used the automatic contamination setting and produced the following confusion matrix:

```text
[[185  15]
 [  0  50]]
```

The model detected all 50 anomalies but incorrectly classified 15 normal observations as anomalous.

The accuracy was 94%, with an anomaly precision of approximately 0.77 and recall of 1.00.

This showed that the model could identify extreme anomalies but also produced some false positives.

## 6. Experiments

### Experiment 1: Effect of Contamination

The objective was to investigate how different contamination values affect model performance.

The model was tested using contamination values of 0.01, 0.05, and 0.10 while keeping the other parameters unchanged.

The results showed that all 50 extreme anomalies were detected in every experiment. However, false positives increased from 1 to 15 as contamination increased.

The contamination value of 0.01 performed best on this dataset because it produced the fewest false positives.

### Experiment 2: Testing with Difficult Anomalies

The objective was to investigate whether the model could detect anomalies that closely resembled normal observations.

Fifty additional observations were generated using the same feature distributions as the normal data. These observations were labeled as anomalies and tested using the model.

The confusion matrix was:

```text
[[199   1]
 [ 50   0]]
```

The model detected none of the 50 difficult anomalies.

Although it correctly classified 199 normal observations, it failed to distinguish the difficult anomalies from normal behavior.

This experiment demonstrated an important limitation: if the selected features do not contain meaningful information that distinguishes anomalous behavior from normal behavior, the model may fail to detect those anomalies.

## 7. Failure Analysis

The experiments revealed two types of classification errors.

**False Positives:** Normal observations incorrectly classified as anomalies. In the extreme-anomaly experiment using contamination 0.01, one normal observation was incorrectly flagged.

**False Negatives:** Actual anomalies incorrectly classified as normal. In the difficult-anomaly experiment, all 50 anomalies were missed.

The false-positive result demonstrates that normal system activity can sometimes appear unusual to the model.

The false-negative result demonstrates that the model cannot reliably identify anomalies when their measured behavior is statistically similar to normal observations.

These findings show that anomaly detection depends heavily on the quality and usefulness of the selected features.

## 8. Anomaly Score Analysis

The `decision_function()` method was used to calculate anomaly scores for test observations.

Higher scores generally indicate more normal observations, while lower scores indicate more unusual observations.

The model uses zero as its classification threshold:
- Scores below zero are classified as anomalies.
- Scores greater than or equal to zero are classified as normal.

The anomaly scores provide additional information about how unusual an observation is, beyond simply classifying it as normal or anomalous.

## 9. Limitations and Possible Improvements

The project has several limitations:

1. The dataset is synthetically generated and may not represent every real-world system behavior.
2. The model can produce false positives.
3. It struggles to identify anomalies that resemble normal observations.
4. The six selected features may not capture every important system activity.
5. The model's performance depends on the quality of the training data and the selected parameters.

Possible improvements include:
- Using real system-monitoring data.
- Adding meaningful features such as failed login attempts, requests per second, and unusual process activity.
- Testing additional anomaly-detection algorithms.
- Comparing different parameter configurations.
- Continuously updating the model as normal system behavior changes.

New features should only be added when they provide useful information about the behavior being monitored.

## 10. Conclusion

This project successfully demonstrated the use of Isolation Forest for detecting unusual system behavior.

The model performed well when identifying extreme anomalies, detecting all 50 in the test dataset with a contamination value of 0.01. However, the second experiment demonstrated that the model struggled when anomalies had feature distributions similar to normal observations.

The experiments showed that anomaly detection is not simply about identifying unusual numerical values. It also requires meaningful features, appropriate model configuration, and careful evaluation.

Overall, the project provided practical experience in dataset preparation, unsupervised machine learning, model evaluation, experimentation, visualization, and failure analysis.