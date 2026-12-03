import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

# 1. Ma'lumot (X - xususiyatlar, y - target/maqsad)
X = np.array([[50], [60], [70], [80], [90], [100]])  # uy maydoni (m²)
y = np.array([150, 180, 210, 240, 270, 300])          # narx (ming $)

# 2. Train/test bo'lish (ma'lumotni ikkiga ajratamiz)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 3. Modelni yaratish va o'rgatish
model = LinearRegression()
model.fit(X_train, y_train)

# 4. Bashorat qilish
y_pred = model.predict(X_test)

# 5. Baholash
print("Koeffitsient:", model.coef_)      # necha $ har bir m² uchun
print("Intercept:", model.intercept_)
print("MSE:", mean_squared_error(y_test, y_pred))
print("R²:", r2_score(y_test, y_pred))

# Yangi uy uchun bashorat
new_house = np.array([[120]])
print("120 m² uy narxi:", model.predict(new_house))

rng = np.random.default_rng(42)
y = 3 * X.ravel() + rng.normal(0, 10, size=len(X))