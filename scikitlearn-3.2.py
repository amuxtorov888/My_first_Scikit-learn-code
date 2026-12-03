import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ------------------------------------------------------------
# 1. Ma'lumotlarni yuklash
# ------------------------------------------------------------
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
# 3. Masshtablash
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

# ------------------------------------------------------------
# 5. Random Forest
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
# 6. Cross-validation
# ------------------------------------------------------------
cv_scores = cross_val_score(
    rf, X, y, cv=5, scoring="neg_mean_absolute_error", n_jobs=-1
)
print(f"\nRF CV MAE (5-fold): {-cv_scores.mean():.3f} ± {cv_scores.std():.3f}")

# ------------------------------------------------------------
# 7. Feature importance jadvali
# ------------------------------------------------------------
comparison = pd.DataFrame({
    "feature": feature_names,
    "linear_coef_abs": np.abs(lin_model.coef_),
    "rf_importance": rf.feature_importances_,
}).sort_values("rf_importance", ascending=False)

print("\nXususiyatlar muhimligi:")
print(comparison.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

# ============================================================
# 8. GRAFIKLAR
# ============================================================

# --- Grafik 1: Haqiqiy va bashorat qilingan narx ---
fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharex=True, sharey=True)
lim = [0, max(y_test.max(), y_pred_lin.max(), y_pred_rf.max())]

for ax, pred, title, mae in [
    (axes[0], y_pred_lin, "Chiziqli regressiya", mae_lin),
    (axes[1], y_pred_rf, "Random Forest", mae_rf),
]:
    ax.scatter(y_test, pred, alpha=0.25, s=8)
    ax.plot(lim, lim, "r--", label="Ideal (y = x)")
    ax.set_title(f"{title} (MAE = {mae:.3f})")
    ax.set_xlabel("Haqiqiy narx (100 000$)")
    ax.legend()
axes[0].set_ylabel("Bashorat qilingan narx (100 000$)")
fig.suptitle("Haqiqiy va bashorat qilingan narxlar")
fig.tight_layout()
fig.savefig("plot_1_actual_vs_predicted.png", dpi=150)

# --- Grafik 2: Xatolar (residuals) taqsimoti ---
fig, ax = plt.subplots(figsize=(8, 5))
ax.hist(y_test - y_pred_lin, bins=60, alpha=0.6, label="Chiziqli regressiya")
ax.hist(y_test - y_pred_rf, bins=60, alpha=0.6, label="Random Forest")
ax.axvline(0, color="black", linestyle="--")
ax.set_title("Xatolar taqsimoti (haqiqiy − bashorat)")
ax.set_xlabel("Xato (100 000$)")
ax.set_ylabel("Uylar soni")
ax.legend()
fig.tight_layout()
fig.savefig("plot_2_residuals.png", dpi=150)

# --- Grafik 3: Xususiyatlar muhimligi va koeffitsientlar ---
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

rf_sorted = comparison.sort_values("rf_importance")
axes[0].barh(rf_sorted["feature"], rf_sorted["rf_importance"])
axes[0].set_title("Random Forest: feature importance")
axes[0].set_xlabel("Muhimlik")

coefs = pd.Series(lin_model.coef_, index=feature_names).sort_values()
colors = ["tab:red" if c < 0 else "tab:green" for c in coefs]
axes[1].barh(coefs.index, coefs.values, color=colors)
axes[1].axvline(0, color="black", linewidth=0.8)
axes[1].set_title("Chiziqli regressiya: koeffitsientlar")
axes[1].set_xlabel("Koeffitsient (masshtablangan xususiyatlar)")

fig.tight_layout()
fig.savefig("plot_3_importance_vs_coef.png", dpi=150)

# --- Grafik 4: Modellar metrikalarini solishtirish ---
metrics = ["MAE", "RMSE"]
lin_vals = [mae_lin, rmse_lin]
rf_vals = [mae_rf, rmse_rf]
x = np.arange(len(metrics))
width = 0.35

fig, ax = plt.subplots(figsize=(7, 5))
b1 = ax.bar(x - width / 2, lin_vals, width, label="Chiziqli regressiya")
b2 = ax.bar(x + width / 2, rf_vals, width, label="Random Forest")
ax.bar_label(b1, fmt="%.3f")
ax.bar_label(b2, fmt="%.3f")
ax.set_xticks(x)
ax.set_xticklabels(metrics)
ax.set_ylabel("Xato (kichikroq = yaxshiroq)")
ax.set_title("Modellar taqqoslanishi")
ax.legend()
fig.tight_layout()
fig.savefig("plot_4_model_comparison.png", dpi=150)

# Barcha grafiklarni ko'rsatish
plt.show()