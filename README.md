# 🏠 House Price Predictor

A machine learning project that predicts house prices based on property features. It uses the [Kaggle Housing Prices Dataset](https://www.kaggle.com/datasets/yasserh/housing-prices-dataset) and provides both a Flask API and a Streamlit web interface for predictions.

## Project Structure

```
house-price-predictor/
├── pyproject.toml          # Project metadata & dependencies (uv)
├── uv.lock                 # Lockfile for reproducible installs
├── data_processing.py      # Step 1-2: Load and preprocess data
├── train_model.py          # Step 3-4: Train & evaluate models, save best
├── app.py                  # Step 5: Flask API backend
├── streamlit_app.py        # Step 6: Streamlit UI (alternative frontend)
├── download_data.py        # Utility: Download dataset from Kaggle
├── .env                    # Environment variables (not committed)
├── .gitignore              # Git ignore rules
├── data/
│   ├── Housing.csv             # Raw dataset (545 samples, 13 features)
│   └── housing_processed.csv   # Cleaned & encoded dataset
├── models/
│   ├── model.pkl           # Trained model (best of LR vs RF)
│   └── features.pkl        # Feature column names
└── templates/
    └── index.html          # Flask HTML form frontend
```

## Dataset

The dataset contains **545 housing records** with the following features:

| Feature | Description |
|---------|-------------|
| `area` | Area in square feet |
| `bedrooms` | Number of bedrooms |
| `bathrooms` | Number of bathrooms |
| `stories` | Number of stories |
| `mainroad` | Whether located on main road (yes/no) |
| `guestroom` | Whether has a guest room (yes/no) |
| `basement` | Whether has a basement (yes/no) |
| `hotwaterheating` | Whether has hot water heating (yes/no) |
| `airconditioning` | Whether has air conditioning (yes/no) |
| `parking` | Number of parking spots |
| `prefarea` | Whether in a preferred area (yes/no) |
| `furnishingstatus` | Furnished / Semi-furnished / Unfurnished |

**Target variable:** `price`

## Steps to Run

### 1. Set Up the Environment

```bash
uv sync
```

This installs all dependencies into `.venv/` using the lockfile (`uv.lock`).

To run any script:

```bash
uv run <script.py>
```

### 2. Download Data (Optional — already included)

If you need to re-download the dataset from Kaggle:

```bash
uv run download_data.py
```

> **Note:** You'll need a valid Kaggle API token. Set `KAGGLE_API_TOKEN` in your `.env` file.

### 3. Process Data

Load the raw CSV, encode categorical variables, and save the cleaned dataset:

```bash
uv run data_processing.py
```

This script:
- Loads `data/Housing.csv`
- Encodes binary columns (`yes/no` → `1/0`)
- Maps furnishing status (`furnished=2`, `semi-furnished=1`, `unfurnished=0`)
- Saves processed data to `data/housing_processed.csv`

### 4. Train the Model

Train both Linear Regression and Random Forest models, evaluate them, and save the best one:

```bash
uv run train_model.py
```

This script:
- Splits data 80/20 (train/test)
- Trains **Linear Regression** and **Random Forest Regressor**
- Compares using MAE and R² score
- Saves the best model to `models/model.pkl`
- Saves feature names to `models/features.pkl`

### 5. Run the Flask App

```bash
uv run app.py
```

- Web form available at: `http://localhost:5000`
- JSON API endpoint: `POST /predict` with feature values as JSON

**Example API call:**

```bash
curl -X POST http://localhost:5000/predict \
  -H "Content-Type: application/json" \
  -d '{"area": 5000, "bedrooms": 3, "bathrooms": 2, "stories": 2, "mainroad": 1, "guestroom": 0, "basement": 0, "hotwaterheating": 0, "airconditioning": 1, "parking": 2, "prefarea": 1, "furnishingstatus": 1}'
```

### 6. Run the Streamlit App (Alternative UI)

```bash
uv run streamlit run streamlit_app.py
```

Opens an interactive web UI with sliders and dropdowns for inputting house features.

## Tech Stack

- **Python 3** (managed via [uv](https://docs.astral.sh/uv/))
- **pandas** — Data loading & processing
- **scikit-learn** — Model training (Linear Regression, Random Forest)
- **Flask** — REST API + HTML form backend
- **Streamlit** — Interactive web UI
- **joblib** — Model serialization

## Model Performance

The training script compares two models and selects the best based on R² score:

| Model | Metric |
|-------|--------|
| Linear Regression | MAE, R² |
| Random Forest (100 trees) | MAE, R² |

The currently saved model is **Linear Regression**.
