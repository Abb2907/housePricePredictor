"""
Step 3 & 4: Train models (Linear Regression + Random Forest) and save them.
"""

import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from data_processing import load_and_process_data


def train_models():
    """Train Linear Regression and Random Forest, save the best one."""
    df, feature_cols, target_col = load_and_process_data()

    X = df[feature_cols]
    y = df[target_col]

    # Split data: 80% train, 20% test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    print(f"\nTrain size: {len(X_train)}, Test size: {len(X_test)}")

    # --- Model 1: Linear Regression ---
    lr_model = LinearRegression()
    lr_model.fit(X_train, y_train)
    lr_pred = lr_model.predict(X_test)

    lr_mae = mean_absolute_error(y_test, lr_pred)
    lr_r2 = r2_score(y_test, lr_pred)
    print(f"\n--- Linear Regression ---")
    print(f"MAE: ${lr_mae:,.0f}")
    print(f"R² Score: {lr_r2:.4f}")

    # --- Model 2: Random Forest ---
    rf_model = RandomForestRegressor(n_estimators=100, random_state=42)
    rf_model.fit(X_train, y_train)
    rf_pred = rf_model.predict(X_test)

    rf_mae = mean_absolute_error(y_test, rf_pred)
    rf_r2 = r2_score(y_test, rf_pred)
    print(f"\n--- Random Forest ---")
    print(f"MAE: ${rf_mae:,.0f}")
    print(f"R² Score: {rf_r2:.4f}")

    # Save the best model
    if rf_r2 > lr_r2:
        best_model = rf_model
        best_name = "Random Forest"
    else:
        best_model = lr_model
        best_name = "Linear Regression"

    print(f"\n✅ Best model: {best_name}")

    # Save model and feature list
    joblib.dump(best_model, "models/model.pkl")
    joblib.dump(feature_cols, "models/features.pkl")
    print("Model saved to models/model.pkl")
    print("Feature list saved to models/features.pkl")

    return best_model, feature_cols


if __name__ == "__main__":
    train_models()
