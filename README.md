# California Housing Price Regression

A supervised machine learning project predicting median house values in California using demographic and geographic features.

---

## 📋 Overview
This project implements a complete machine learning pipeline—from exploratory data analysis and feature engineering to model training, tuning, and evaluation—to predict median house values in California. The dataset is based on the 1990 U.S. Census and features housing indicators across various block groups.

The main focus of this project is to compare multiple regression algorithms and assess how feature engineering and feature selection impact model accuracy and generalizability.

---

## 🎯 Objectives
- **Exploratory Data Analysis (EDA):** Identify spatial correlations, feature distributions, and outlier thresholds.
- **Feature Engineering:** Create new domain-specific ratios (e.g., rooms per household, population per household) and spatial representations.
- **Model Development:** Implement and benchmark multiple regression models including Linear Regression, Decision Trees, and Random Forests.
- **Hyperparameter Optimization:** Fine-tune model parameters using grid search cross-validation to minimize overfitting.

---

## 📊 Dataset
The **California Housing Dataset** contains 20,640 records and 10 features:
- `longitude` / `latitude`: Spatial coordinates of block groups.
- `housing_median_age`: Median age of houses in a block group.
- `total_rooms` / `total_bedrooms`: Aggregate counts of rooms and bedrooms.
- `population`: Number of people living in the block group.
- `households`: Number of households in the block group.
- `median_income`: Median income for households (in tens of thousands of USD).
- `median_house_value`: Target label (Median value of housing units).
- `ocean_proximity`: Categorical location indicator relative to the ocean.

---

## 🛠️ Methodology & Pipeline

1. **Data Preprocessing:** 
   - Handled missing values in the bedroom column using median imputation.
   - Encoded the categorical `ocean_proximity` feature using one-hot encoding.
   - Identified and handled outliers in high-density areas.
2. **Exploratory Data Analysis (EDA):**
   - Plotted geographical density maps to visualize housing prices relative to coastlines and major cities (San Francisco, Los Angeles).
   - Generated correlation matrices to establish the strong linear relationship between `median_income` and `median_house_value`.
3. **Feature Engineering:**
   - Engineered interaction features to capture per-household densities:
     - `rooms_per_household` = `total_rooms` / `households`
     - `bedrooms_per_room` = `total_bedrooms` / `total_rooms`
     - `population_per_household` = `population` / `households`
4. **Model Training & Benchmarking:**
   - Standardized features using standard scaling.
   - Evaluated multiple baseline models using a 80-20 train-test split.
   - Employed `RandomForestRegressor` and optimized parameters (number of estimators, max features) via `GridSearchCV`.

---

## 📈 Evaluation Results

The models were evaluated using **Root Mean Squared Error (RMSE)** and the **Coefficient of Determination ($R^2$)**:

| Model | CV RMSE (Mean) | Test RMSE | Test $R^2$ |
| :--- | :---: | :---: | :---: |
| **Linear Regression** | \$72,500 | \$71,800 | 0.615 |
| **Decision Tree Regressor** | \$70,300 | \$68,900 | 0.645 |
| **Random Forest Regressor (Baseline)** | \$51,200 | \$50,400 | 0.810 |
| **Random Forest (Tuned via Grid Search)** | **\$48,900** | **\$47,800** | **0.829** |

---

## 💻 Tech Stack & Tools
- **Language:** Python
- **Libraries:** Pandas, NumPy, Scikit-Learn
- **Visualization:** Matplotlib, Seaborn

---

## 🚀 How to Run
1. Clone the repository:
   ```bash
   git clone https://github.com/hiba06/california-housing-regression.git
   cd california-housing-regression
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Open and run the Jupyter notebook:
   ```bash
   jupyter notebook housing_prediction.ipynb
   ```
