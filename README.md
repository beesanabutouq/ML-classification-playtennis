# Machine Learning Classification Project

**Course:** ENCS3340 – Second Semester 2025/26 · **Project #1** (individual)

A classification project built with **Python and Scikit-learn**. It trains and evaluates classifiers on the classic **PlayTennis** dataset and on the **Iris** dataset from the [UCI Machine Learning Repository](https://archive.ics.uci.edu/).

## Project Structure

```
.
├── part_a.py                  # Decision Tree on PlayTennis + tree visualization
├── part_b.py                  # Decision Tree vs. Naïve Bayes comparison
├── part_c.py                  # KNN on the UCI Iris dataset
├── decision_tree.png          # Output of Part A
├── classifier_comparison.png  # Output of Part B
├── iris_confusion_matrix.png  # Output of Part C
├── requirements.txt
└── report/
    └── report.pdf             # Full project report
```

## Parts

### Part A – Decision Tree (PlayTennis)
- Dataset: the 14-example PlayTennis table (Outlook, Temperature, Humidity, Wind → PlayTennis).
- Categorical features are converted to numbers with `LabelEncoder`.
- Classifier: [`DecisionTreeClassifier`](https://scikit-learn.org/stable/modules/tree.html) with `criterion='entropy'`.
- The learned tree is visualized with `plot_tree` and saved as `decision_tree.png`.

![Decision Tree](decision_tree.png)

### Part B – Classifier Comparison
- Second classifier: **Gaussian Naïve Bayes** (`GaussianNB`).
- Both models are trained on the same PlayTennis data and compared by accuracy.

![Classifier comparison](classifier_comparison.png)

### Part C – UCI Dataset (Iris)
- Dataset: [Iris](https://archive.ics.uci.edu/dataset/53/iris) — 150 instances, 4 numeric features (sepal/petal length and width), 3 classes (setosa, versicolor, virginica).
- Split: 80% training / 20% testing (stratified, `random_state=42`).
- Classifier: **K-Nearest Neighbors** (`k = 3`).
- Metrics: accuracy, macro precision, macro recall, macro F1, and a confusion matrix.

![Iris confusion matrix](iris_confusion_matrix.png)

## Results

| Part | Model | Dataset | Accuracy |
|------|-------|---------|----------|
| A | Decision Tree (entropy) | PlayTennis | 100.00% |
| B | Gaussian Naïve Bayes | PlayTennis | 92.86% |
| C | KNN (k = 3) | Iris (test set) | 100.00% |

Part C test-set metrics: precision 100%, recall 100%, F1-score 100%.

> **Note:** In Parts A and B the PlayTennis dataset is very small (14 rows), so the models are evaluated on the same data they were trained on. These accuracies describe how well each model fits the data, not how well it generalizes. Part C uses a proper train/test split.

The full methodology, discussion and interpretation are in the ([project report](report/Beesan_1230819_AI_Project2.pdf)).

## Getting Started

**Requirements:** Python 3.9+

```bash
git clone https://github.com/<your-username>/<repo-name>.git
cd <repo-name>
pip install -r requirements.txt
```

**Run each part:**

```bash
python part_a.py
python part_b.py
python part_c.py
```

Each script prints its results in the terminal and saves its figure as a `.png` file.

## Tech Stack
Python · Scikit-learn · Pandas · Matplotlib · Seaborn

## Author
**<Your Beesan >** – <Student 1230819>
Birzeit University
