# Bike Sharing: Comparing Regression Models

**DATASCI 347 Final Project**

Sumaya Abdi, Caden Carver-Longley, Jennifer Gu, and Eika Zhou

## Abstract

## 1. Introduction

### 1.1 Research Question and Motivation

Bike-sharing systems allow riders to rent and return bicycles at stations across a city. However, rental demand varies substantially depending on time, calendar factors, and weather conditions, making efficient fleet management challenging.

**Research Question:** How much do calendar factors and weather conditions contribute to predicting hourly bike rental demand, and does the answer depend on the regression model used?

**Motivation:**

- **Practical:** Understanding hourly rental demand can inform fleet allocation, bicycle rebalancing, capacity planning, and future e-bike expansion.
- **Methodological:** Comparing linear, regularized, and tree-based regression models helps identify the relative importance of predictors and evaluate the trade-offs among model complexity, predictive accuracy, and interpretability.

### 1.2 Proposed Approach

We compare seven regression models, from interpretable linear models to flexible tree ensembles, to examine whether regularization and nonlinear modeling improve hourly bike rental demand prediction.

| Model | Purpose |
|---|---|
| OLS | Interpretable linear baseline |
| Ridge | Coefficient shrinkage |
| Lasso | Regularization and variable selection |
| Regression Tree | Nonlinear relationships and feature interactions |
| Random Forest | Variance reduction by averaging trees |
| Gradient Boosting | Sequential error correction |
| XGBoost | Regularized and optimized boosting |

**Why this approach?**

Using the same evaluation framework across models allows us to assess the benefits of regularization, nonlinear modeling, and ensemble methods. We also compare calendar-only, weather-only, and combined feature sets using Random Forest to examine their relative predictive contributions. Beyond predictive accuracy, we investigate whether increasing model complexity improves performance and whether important predictors remain consistent across models.

### 1.3 Related Work

[Sathishkumar and Cho (2020)](https://doi.org/10.1080/22797254.2020.1725789) predicted hourly bike rental demand with Seoul Bike and Capital Bikeshare data. They compared rule-based and tree-based models, including CUBIST, regularized random forest, and CART, and found temperature and hour of day most influential.

We focus on Capital Bikeshare and add OLS, Ridge, Lasso, Gradient Boosting, and XGBoost. We also use Random Forest to compare calendar-only, weather-only, and combined feature sets, and check whether key predictors stay consistent across tree-based models.

## 2. Setup

### 2.1 Dataset Description

### 2.2 Data Preprocessing

### 2.3 Experimental Design and Evaluation Metrics

### 2.4 Models and Hyperparameters

### 2.5 Computing Environment

## 3. Results

### 3.1 Ordinary Least Squares (OLS)

### 3.2 Ridge and Lasso Regression

### 3.3 Regression Trees

### 3.4 Random Forest

### 3.5 Gradient Boosting

### 3.6 XGBoost

### 3.7 Overall Model Performance Comparison

### 3.8 Feature Importance Comparison

## 4. Discussion

### 4.1 Key Findings and Interpretation

### 4.2 Comparison with Existing Approaches

### 4.3 Limitations and Future Directions

## 5. Conclusion

## 6. References

## 7. Reproduction Instructions

### 7.1 Repository Structure

```text
bikesharingdatasci347/
├── data/
│   └── hour.csv
├── figures/
├── tables/
├── bike_sharing_analysis.ipynb
├── requirements.txt
└── README.md
```

- `data/`: Original hourly bike-sharing dataset.
- `figures/`: Visualizations generated from the experiments.
- `tables/`: Numerical results, model coefficients, and performance metrics.
- `bike_sharing_analysis.ipynb`: Code for data preprocessing, model training, hyperparameter tuning, evaluation, and visualization.
- `requirements.txt`: Required Python packages and their versions.
- `README.md`: Project documentation and reproduction instructions.

### 7.2 Installation and Dependencies

Clone the repository and navigate to the project directory:

```bash
git clone https://github.com/jennifergu65/bikesharingdatasci347.git
cd bikesharingdatasci347
```

Install the required Python packages:

```bash
pip install -r requirements.txt
```

### 7.3 Running the Notebook

Open `bike_sharing_analysis.ipynb` in Jupyter Notebook, Google Colab, or VS Code. Ensure that the repository root is the working directory and run all cells in order.

Outputs are saved in the notebook. Figures and numerical results are also available in `figures/` and `tables/`.

**Note:** The current XGBoost configuration requires a CUDA-compatible GPU. Training and cross-validation time may vary depending on available computing resources.

## 8. Contributions and AI Statement

### 8.1 Team Member Contributions

### 8.2 AI Usage Statement