from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, f1_score

# 1. Ma'lumotni yuklash (tayyor dataset: ko'krak bezi saratoni, 2 sinfli)
X, y = load_breast_cancer(return_X_y=True)

# 2. Train / Test ga bo'lish (stratify: sinf nisbati saqlanadi)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 3. Model va giperparametrlar to'ri
model = RandomForestClassifier(random_state=42)

param_grid = {
    "max_depth": [3, 5, 10],
    "n_estimators": [50, 100],
}

# 4. GridSearchCV (faqat train ma'lumotida)
grid = GridSearchCV(model, param_grid, cv=3, scoring="f1", n_jobs=-1)
grid.fit(X_train, y_train)

print("Eng yaxshi parametrlar:", grid.best_params_)
print("Eng yaxshi CV F1 bali :", round(grid.best_score_, 4))

best_model = grid.best_estimator_

# 5. Test to'plamida yakuniy baho
y_pred = grid.predict(X_test)
print("Test F1 bali          :", round(f1_score(y_test, y_pred), 4))
print()
print(classification_report(y_test, y_pred))