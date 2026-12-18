# Machine Learning Classification Project

**Course:** ENCS3340 – Artificial Intelligence, Second Semester 2025/26
**Project #1** (individual)

## Overview
This project applies classification algorithms using **Scikit-learn** and evaluates them on two datasets: the classic **PlayTennis** dataset and a dataset from the **UCI Machine Learning Repository**.

## Project Parts

### Part A – Decision Tree (PlayTennis)
- Trains a Decision Tree classifier on the PlayTennis dataset.
- Visualizes the generated tree.
- Interprets the learned rules.

### Part B – Classifier Comparison
- Implements a second classifier: **<Naïve Bayes / KNN / SVM / ...>**.
- Compares its results with the Decision Tree and discusses the differences.

### Part C – UCI Dataset
- **Dataset:** <dataset name> (<link>)
- **Instances:** <N> | **Features:** <N> | **Target:** <target name>
- 80/20 train–test split.
- **Classifier:** <name>
- **Metrics:** accuracy, confusion matrix, precision, recall, F1-score.

## Results

| Part | Model | Accuracy |
|------|-------|----------|
| A | Decision Tree (PlayTennis) | <x> |
| B | <Second classifier> (PlayTennis) | <x> |
| C | <Classifier> (UCI) | <x> |

![Decision Tree](figures/decision_tree.png)

The full methodology, visualizations and discussion are in [`report/report.pdf`](report/report.pdf).

## Getting Started

### Requirements
- Python 3.9+

```bash
git clone https://github.com/<your-username>/ml-classification-playtennis-uci.git
cd ml-classification-playtennis-uci
pip install -r requirements.txt
```

### Run
```bash
python src/part_a_decision_tree.py
python src/part_b_classifier_comparison.py
python src/part_c_uci_dataset.py
```

## Tech Stack
Python, Scikit-learn, Pandas, NumPy, Matplotlib

## Author
<Your Name> – <Student ID>
Birzeit University
