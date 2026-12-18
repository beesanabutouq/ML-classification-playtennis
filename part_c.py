import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, precision_score, recall_score, f1_score

# ==========================================
# 1. Load UCI Iris Dataset
# ==========================================
iris = load_iris()
X = iris.data
y = iris.target

# ==========================================
# 2. Train / Test Split (80% Training, 20% Testing)
# ==========================================
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# ==========================================
# 3. Train Classifier (KNN)
# ==========================================
# Using K-Nearest Neighbors Classifier
knn_model = KNeighborsClassifier(n_neighbors=3)
knn_model.fit(X_train, y_train)

# Predictions on Testing Set
y_pred = knn_model.predict(X_test)

# ==========================================
# 4. Evaluation Metrics Calculation
# ==========================================
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, average='macro')
recall = recall_score(y_test, y_pred, average='macro')
f1 = f1_score(y_test, y_pred, average='macro')
cm = confusion_matrix(y_test, y_pred)

# Display Numerical Results in Terminal
print("=== Part C: UCI Iris Dataset Results ===")
print(f"Accuracy  : {accuracy * 100:.2f}%")
print(f"Precision : {precision * 100:.2f}%")
print(f"Recall    : {recall * 100:.2f}%")
print(f"F1-Score  : {f1 * 100:.2f}%\n")
print("Confusion Matrix Layout:")
print(cm)

# ==========================================
# 5. Visualize Confusion Matrix
# ==========================================
plt.figure(figsize=(6, 4))
sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues',
    xticklabels=iris.target_names,
    yticklabels=iris.target_names
)
plt.title("Confusion Matrix - Iris Dataset")
plt.ylabel("Actual Label")
plt.xlabel("Predicted Label")
plt.tight_layout()

# Save the matrix image for the report
plt.savefig("iris_confusion_matrix.png", dpi=300)
plt.show()