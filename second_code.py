import numpy as np
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error

# 1. Загружаем данные
housing = fetch_california_housing()
X, y = housing.data, housing.target

# 2. Делим на обучающую и тестовую выборки
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 3. Масштабируем признаки
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 4. Обучаем модель
model = LinearRegression()
model.fit(X_train_scaled, y_train)

# 5. Делаем предсказания
y_pred = model.predict(X_test_scaled)

# 6. Оцениваем качество
mae = mean_absolute_error(y_test, y_pred)
print(f"Средняя абсолютная ошибка: {mae:.2f}")

