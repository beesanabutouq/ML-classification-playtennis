import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score

# =========================
# PlayTennis Dataset
# =========================

data = {
    'Outlook': [
        'Sunny', 'Sunny', 'Overcast', 'Rain',
        'Rain', 'Rain', 'Overcast', 'Sunny',
        'Sunny', 'Rain', 'Sunny', 'Overcast',
        'Overcast', 'Rain'
    ],

    'Temperature': [
        'Hot', 'Hot', 'Hot', 'Mild',
        'Cool', 'Cool', 'Cool', 'Mild',
        'Cool', 'Mild', 'Mild', 'Mild',
        'Hot', 'Mild'
    ],

    'Humidity': [
        'High', 'High', 'High', 'High',
        'Normal', 'Normal', 'Normal', 'High',
        'Normal', 'Normal', 'Normal', 'High',
        'Normal', 'High'
    ],

    'Wind': [
        'Weak', 'Strong', 'Weak', 'Weak',
        'Weak', 'Strong', 'Strong', 'Weak',
        'Weak', 'Weak', 'Strong', 'Strong',
        'Weak', 'Strong'
    ],

    'PlayTennis': [
        'No', 'No', 'Yes', 'Yes',
        'Yes', 'No', 'Yes', 'No',
        'Yes', 'Yes', 'Yes', 'Yes',
        'Yes', 'No'
    ]
}

# =========================
# Create DataFrame
# =========================

df = pd.DataFrame(data)

# =========================
# Convert categorical values to numbers
# =========================

encoder = LabelEncoder()

for column in df.columns:
    df[column] = encoder.fit_transform(df[column])

# =========================
# Features and Target
# =========================

X = df.drop('PlayTennis', axis=1)
y = df['PlayTennis']

# =========================
# Decision Tree Classifier
# =========================

model = DecisionTreeClassifier(
    criterion='entropy',
    random_state=42
)

model.fit(X, y)

# =========================
# Predictions and Accuracy
# =========================

predictions = model.predict(X)

accuracy = accuracy_score(y, predictions)

print(f"Accuracy = {accuracy * 100:.2f}%")

# =========================
# Visualize Decision Tree
# =========================

plt.figure(figsize=(12, 8))

plot_tree(
    model,
    feature_names=X.columns,
    class_names=['No', 'Yes'],
    filled=True,
    rounded=True
)

plt.title("PlayTennis Decision Tree")

plt.tight_layout()

plt.savefig("decision_tree.png")

plt.show()