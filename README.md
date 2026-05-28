# Body Fat Percentage Predictor

![Streamlit App Screenshot](images/screenshot.png)

A machine learning project that predicts body fat percentage from 5 body measurements: **Density, Abdomen, Chest, Hip, Weight**.  
The model was selected via hyperparameter tuning (Random Forest vs SVR) after exploratory data analysis, outlier detection, and feature selection.

## Features
- **EDA** – distribution plots, Q‑Q plots, boxplots, correlation heatmap
- **Outlier detection** – Z‑score analysis
- **Feature selection** – mutual information and ExtraTrees importance
- **Modeling** – Decision Tree baseline, Random Forest, SVR
- **Hyperparameter tuning** – `RandomizedSearchCV` with 5‑fold cross‑validation
- **Evaluation** – R² score on train and test sets
- **Interactive web app** – Streamlit interface for instant predictions
- **Model persistence** – saved with `pickle`

## Dataset
- Source: `bodyfat.csv` (publicly available body measurement data)
- Target: `BodyFat` (percentage)
- Features used: Density, Abdomen, Chest, Hip, Weight (the top 5 by mutual information)


## Setup
1. Clone the repository and create a virtual environment.
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. (Optional) Run the Jupyter notebook notebook.ipynb to reproduce all steps and generate bodyfatpredictor.pkl.
4. Launch the Streamlit app:
    ```bash
    streamlit run app.py
    ```
The app will open in your browser. Enter the 5 measurements and click Predict.


## Methodology
1. Exploratory Analysis – histograms, Q‑Q plots, boxplots, pairplots, correlation heatmap, VIF calculation.

2. Outlier Detection – Z‑scores (|Z|>3) identified anomalous entries; they were left in the dataset as tree‑based models are robust to them.

3. Feature Selection – mutual information and ExtraTrees were used to rank features; the top 5 were retained.

4. Baseline – a full Decision Tree was heavily overfit; cost‑complexity pruning was explored.

5. Model Tuning – RandomizedSearchCV (10 iterations, 5‑fold CV, negative MSE) compared:

6. RandomForestRegressor (extended parameter grid)

7. SVR (linear/rbf/poly kernels, gamma, epsilon)

8. Evaluation – the best model was selected by CV score, then evaluated on the held‑out test set (R² reported).

9. Deployment – the best estimator was serialized and embedded into a Streamlit app with 5 input fields.


## Results
Best model achieved R² ≈ 0.99 on the test set.

Most influential features: Abdomen, Chest, Weight, Hip, Density (according to mutual information and tree‑based importance).