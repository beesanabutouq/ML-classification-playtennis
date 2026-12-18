import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score

# ==========================================
# 1. PlayTennis Dataset Setup
# ==========================================
data = {
    'Outlook': ['Sunny', 'Sunny', 'Overcast', 'Rain', 'Rain', 'Rain', 'Overcast', 'Sunny', 'Sunny', 'Rain', 'Sunny', 'Overcast', 'Overcast', 'Rain'],
    'Temperature': ['Hot', 'Hot', 'Hot', 'Mild', 'Cool', 'Cool', 'Cool', 'Mild', 'Cool', 'Mild', 'Mild', 'Mild', 'Hot', 'Mild'],
    'Humidity': ['High', 'High', 'High', 'High', 'Normal', 'Normal', 'Normal', 'High', 'Normal', 'Normal', 'Normal', 'High', 'Normal', 'High'],
    'Wind': ['Weak', 'Strong', 'Weak', 'Weak', 'Weak', 'Strong', 'Strong', 'Weak', 'Weak', 'Weak', 'Strong', 'Strong', 'Weak', 'Strong'],
    'PlayTennis': ['No', 'No', 'Yes', 'Yes', 'Yes', 'No', 'Yes', 'No', 'Yes', 'Yes', 'Yes', 'Yes', 'Yes', 'No']
}
df = pd.DataFrame(data)

# Encoding categorical strings to numbers
encoder = LabelEncoder()
for column in df.columns:
    df[column] = encoder.fit_transform(df[column])

X = df.drop('PlayTennis', axis=1)
y = df['PlayTennis']

# ==========================================
# 2. Classifier 1: Decision Tree
# ==========================================
dt_model = DecisionTreeClassifier(criterion='entropy', random_state=42)
dt_model.fit(X, y)
dt_preds = dt_model.predict(X)
dt_accuracy = accuracy_score(y, dt_preds)

# ==========================================
# 3. Classifier 2: Naive Bayes (GaussianNB)
# ==========================================
nb_model = GaussianNB()
nb_model.fit(X, y)
nb_preds = nb_model.predict(X)
nb_accuracy = accuracy_score(y, nb_preds)

# ==========================================
# 4. Display Results in Terminal
# ==========================================
print("=== Classification Accuracy Comparison ===")
print(f"Decision Tree Classifier Accuracy : {dt_accuracy * 100:.2f}%")
print(f"Naive Bayes Classifier Accuracy    : {nb_accuracy * 100:.2f}%")

# ==========================================
# 5. Visualize the Comparison (Bar Chart)
# ==========================================
classifiers = ['Decision Tree', 'Naive Bayes']
accuracies = [dt_accuracy * 100, nb_accuracy * 100]

plt.figure(figsize=(6, 5))
bars = plt.bar(classifiers, accuracies, color=['#4F81BD', '#C0504D'], width=0.4)


for bar in bars:
    yval = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2.0, yval + 1, f"{yval:.2f}%", ha='center', va='bottom', fontweight='bold')

plt.ylim(0, 110)
plt.ylabel('Accuracy (%)')
plt.title('Classifier Accuracy Comparison (PlayTennis)')
plt.tight_layout()


plt.savefig("classifier_comparison.png", dpi=300)
plt.show()