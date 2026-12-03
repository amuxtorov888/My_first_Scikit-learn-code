from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# Mashhur Iris dataset (gul turlarini bashorat qilish)
iris = load_iris()
X, y = iris.data, iris.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("Aniqlik (accuracy):", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))

# Ehtimolliklarni ko'rish
print(model.predict_proba(X_test[:5]))
