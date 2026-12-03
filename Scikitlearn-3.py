import numpy as np
import pandas as pd
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

housing = fetch_california_housing()
X, y = housing.data, housing.target
feature_names = housing.feature_names

# ------------------------------------------------------------
# 2. Train / test ga bo'lish
# ------------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ------------------------------------------------------------
# 3. Masshtablash (fit faqat train'da, data leakage bo'lmasligi uchun)
# ------------------------------------------------------------
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ------------------------------------------------------------
# 4. Chiziqli regressiya
# ------------------------------------------------------------
lin_model = LinearRegression()
lin_model.fit(X_train_scaled, y_train)
y_pred_lin = lin_model.predict(X_test_scaled)

mae_lin = mean_absolute_error(y_test, y_pred_lin)
rmse_lin = np.sqrt(mean_squared_error(y_test, y_pred_lin))
r2_lin = r2_score(y_test, y_pred_lin)

print("=== Chiziqli regressiya ===")
print(f"MAE : {mae_lin:.3f}")
print(f"RMSE: {rmse_lin:.3f}")
print(f"R²  : {r2_lin:.3f}")

print("\nKoeffitsientlar (masshtablangan xususiyatlar):")
for name, coef in zip(feature_names, lin_model.coef_):
    print(f"  {name:<12}: {coef:+.3f}")

# ------------------------------------------------------------
# 5. Random Forest (daraxtlar uchun masshtablash shart emas)
# ------------------------------------------------------------
rf = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
rf.fit(X_train, y_train)
y_pred_rf = rf.predict(X_test)

mae_rf = mean_absolute_error(y_test, y_pred_rf)
rmse_rf = np.sqrt(mean_squared_error(y_test, y_pred_rf))
r2_rf = r2_score(y_test, y_pred_rf)

print("\n=== Random Forest ===")
print(f"MAE : {mae_rf:.3f}")
print(f"RMSE: {rmse_rf:.3f}")
print(f"R²  : {r2_rf:.3f}")

# ------------------------------------------------------------
# 6. Cross-validation (ishonchliroq baho)
# ------------------------------------------------------------
cv_scores = cross_val_score(
    rf, X, y, cv=5, scoring="neg_mean_absolute_error", n_jobs=-1
)
print(f"\nRF CV MAE (5-fold): {-cv_scores.mean():.3f} ± {cv_scores.std():.3f}")

# ------------------------------------------------------------
# 7. Feature importance va koeffitsientlarni solishtirish
# ------------------------------------------------------------
comparison = pd.DataFrame({
    "feature": feature_names,
    "linear_coef_abs": np.abs(lin_model.coef_),
    "rf_importance": rf.feature_importances_,
}).sort_values("rf_importance", ascending=False)

print("\nXususiyatlar muhimligi (RF) va |koeffitsient| (chiziqli):")
print(comparison.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

# ------------------------------------------------------------
# 8. Yakuniy taqqoslash
# ------------------------------------------------------------
print("\n=== Xulosa ===")
print(f"Chiziqli regressiya MAE: {mae_lin:.3f}")
print(f"Random Forest MAE      : {mae_rf:.3f}")
print(f"Yaxshilanish           : {(1 - mae_rf / mae_lin) * 100:.1f}%")
