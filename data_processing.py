"""
Step 1 & 2: Load the Kaggle Housing dataset and process it.
Dataset: https://www.kaggle.com/datasets/yasserh/housing-prices-dataset
"""

import pandas as pd
import os


def load_and_process_data(data_path="data/Housing.csv"):
    """Load housing data and return cleaned DataFrame with selected features."""
    if not os.path.exists(data_path):
        raise FileNotFoundError(
            f"{data_path} not found. Run: kaggle datasets download -d yasserh/housing-prices-dataset"
        )

    df = pd.read_csv(data_path)
    print(f"Dataset shape: {df.shape}")
    print(f"Columns: {list(df.columns)}")

    # Check for missing values
    missing = df.isnull().sum().sum()
    print(f"Missing values: {missing}")
    df = df.dropna()

    # Encode binary categorical columns (yes/no -> 1/0)
    binary_cols = ["mainroad", "guestroom", "basement", "hotwaterheating",
                   "airconditioning", "prefarea"]
    for col in binary_cols:
        if col in df.columns:
            df[col] = df[col].map({"yes": 1, "no": 0})

    # Encode furnishing status
    if "furnishingstatus" in df.columns:
        df["furnishingstatus"] = df["furnishingstatus"].map({
            "furnished": 2, "semi-furnished": 1, "unfurnished": 0
        })

    # Select features
    feature_cols = ["area", "bedrooms", "bathrooms", "stories", "mainroad",
                    "guestroom", "basement", "hotwaterheating", "airconditioning",
                    "parking", "prefarea", "furnishingstatus"]
    target_col = "price"

    print(f"\nFeatures used: {feature_cols}")
    print(f"Target: {target_col}")
    print(f"\nBasic statistics:\n{df[feature_cols + [target_col]].describe().round(2)}")

    # Save processed data
    df.to_csv("data/housing_processed.csv", index=False)
    print("\nProcessed data saved to data/housing_processed.csv")

    return df, feature_cols, target_col


if __name__ == "__main__":
    load_and_process_data()
