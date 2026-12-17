# Bike Sharing: Comparing Regression Models

**DATASCI 347 Final Project**

Sumaya Abdi, Caden Carver-Longley, Jennifer Gu, and Eika Zhou

## Abstract 

Our project investigates how calendar and weather factors contribute to predicting hourly bike-sharing demand and whether their relative importance depends on the regression model used. The dataset used has 17,379 hourly Capital Bikeshare records from Washington, D.C. (2011-2012) obtained from the UCI Machine Learning Repository; we compare seven regression models under a standardized 80/20 train-test split and 5-fold cross-validation: Ordinary Least Squares (OLS), Ridge, Lasso, Regression Trees, Random Forest, Gradient Boosting, and XGBoost. Regularized linear models perform nearly identically to the OLS baseline (RMSE=100.44, R²=0.6814), indicating that shrinkage offers little gain over linear assumptions, whereas non-linear tree models yield substantial improvements. A pruned Regression Tree reduces RMSE to 88.98(R²=0.7500), and Random Forest further improves accuracy to an RMSE of 72.20 (R²=0.8354) when combining calendar and weather features-outperforming calendar-only(R² = 0.8000) and weather-only (R² =0.3144) subsets. Gradient Boosting (RMSE=52.88, R²=0.911) and XGBoost (RMSE=53.02, R²=0.911) achieve the strongest overall performance, though with higher computational cost and lower interpretability. Across models, perceived temperature (atemp), peak commuting hours (8 AM, 5 PM, and 6 PM), year-over-year growth (yr), humidity, temperature, and Saturday (weekday_6) consistently emerge as the primary drivers of demand, supporting fleet rebalancing and capacity planning efforts.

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

We use the [Bike Sharing Dataset](https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset) from the UCI Machine Learning Repository, containing 17,379 hourly Capital Bikeshare records from Washington, D.C. (2011–2012), with no missing values.

| Category | Variables |
|---|---|
| Response | Total hourly rentals (`cnt`) |
| Calendar | Season, year, month, hour, holiday, weekday |
| Weather | Temperature, perceived temperature, humidity, wind speed, weather condition |

### 2.2 Data Preprocessing

We remove `casual` and `registered` to prevent target leakage (their sum equals `cnt`), `workingday` due to redundancy with weekday and holiday, and the record ID and date. Categorical variables are dummy-encoded with one reference level omitted, resulting in 52 predictors. For Ridge and Lasso, predictors are standardized within each CV fold.

### 2.3 Experimental Design and Evaluation Metrics

All models use the same random 80/20 train/test split (`random_state=42`). Hyperparameters are selected using shuffled 5-fold cross-validation on the training set (`random_state=123`) to minimize mean validation MSE. The selected models are refitted on the full training set and evaluated on the held-out test set.

| Metric | Description |
|---|---|
| MSE | Mean squared error |
| RMSE | Root mean squared error (rentals per hour) |
| MAE | Mean absolute error (rentals per hour) |
| R² | Coefficient of determination |

### 2.4 Models and Hyperparameters

OLS serves as the baseline without hyperparameter tuning. The remaining models are tuned using grid search, with Gradient Boosting and XGBoost sharing the same search grid for comparison.

| Model | Hyperparameter Search Space |
|---|---|
| OLS | No tuning |
| Ridge / Lasso | 101 logarithmically spaced penalties from 10⁻⁶ to 10⁴ |
| Regression Tree | Up to 50 pruning penalties (`ccp_alpha`); a depth-3 tree is also fitted as a baseline |
| Random Forest | `n_estimators`: 100, 400, 700, 1000; `max_depth`: 15, 25; `min_samples_leaf`: 1, 5; `max_features`: sqrt, 0.5 |
| Gradient Boosting | `n_estimators`: 100, 400, 700, 1000; `learning_rate`: 0.001, 0.01, 0.1; `max_depth`: 1, 3, 5 |
| XGBoost | Same search grid as Gradient Boosting |

Random Forest is tuned separately for each feature set. Selected hyperparameters and their corresponding results are reported in Section 3.

### 2.5 Computing Environment

The analysis uses Python 3.13 with NumPy, pandas, Matplotlib, statsmodels, scikit-learn, and XGBoost. XGBoost is configured to use CUDA for GPU acceleration. Package versions are specified in `requirements.txt`, and reproduction instructions are given in Section 7.

## 3. Results

### 3.1 Ordinary Least Squares (OLS)

The OLS model achieves a test MSE of 10,089.39, RMSE of 100.45, MAE of 74.11, and R² of 0.6814. Holding other predictors constant, demand peaks during commuting hours, with 316 more rentals at 8 AM and 383 more at 5 PM relative to midnight. Demand is higher on Fridays (+17) and Saturdays (+16) than on Sundays and drops on holidays (−26). Predicted demand is 86 rentals per hour higher in 2012 than in 2011. Higher temperatures are associated with greater demand, while humidity and wind speed have negative coefficients. Light rain or snow reduces predicted demand by 65 rentals per hour compared with clear or partly cloudy weather.

### 3.2 Ridge and Lasso Regression

5-fold CV selects λ = 5.01 for Ridge and λ = 0.0079 for Lasso. Both models achieve a test RMSE of 100.44 and R² of 0.6814, nearly identical to OLS, so regularization offers little improvement over the baseline. Validation error remains stable for small penalties but increases as λ becomes large, suggesting underfitting, while Lasso retains all 52 predictors at the selected penalty.

### 3.3 Regression Trees

Regular regression trees with max_depth = 3 (our baseline) achieved an MSE of 20,891.86, an RMSE of 144.54, an MAE of 112.57, and R² of 0.3402. After cost-complexity pruning, the pruned regression tree had an MSE of 7917.38, an RMSE of 88.98, an MAE of 59.01, and an R² of 0.7500. The ccp α, found using 5-fold cross validation, is 7.5921, and the tree depth is 29 with 378 leaves. The top indicator in the pruned tree is atemp (normalized feeling temperature in Celsius), and some other important indicators are hr_8 (8 AM), hr_17 (15 PM), and weekday_6 (Saturday), reflecting OLS results. Overall, the pruned tree performed better than the baseline regression tree, based on the error metrics.

### 3.4 Random Forest
The combined random forest model performed best (RMSE of 72.20, MAE of 47.54 and R² of 0.8354), outperforming Calendar alone(RMSE of 79.58 and R² of 0.8000) and weather alone (RMSE of 147.34 and R² of 0.3144). Cross-validation selected max_depth = 25, max_features = 0.5, min_samples_leaf = 1, and n_estimators = 150 for calendar and combined. Top predictors are atemp, hum, temp, yr, peak commute hours (hr_17, hr_18, hr_8), and weekday_6, improving substantially over the single pruned regression tree.

### 3.5 & 3.6 Gradient Boosting and XGBoost

5-fold CV selects learning rate of 0.1, max depth of 5, and 1000 estimators for both models. Boosting had test RMSE of 52.88 and test R² of 0.911. The XGBoost had test RMSE of 53.02 and test R² of 0.911. Both of these models outperformed all of the other models, and compared almost identical to each other. This confirms that boosting works about the same as XGboost for smaller datasets. They are both less interpretable than other models, and they had much higher training time (around 30 miniutes compared to 15 minutes for the RF).

### 3.7 Overall Model Performance Comparison

Boosting models outperformed all of the other models, which confirms that more computation time should lead to a better result. Ensembles of trees are better than just a single tree, since the RF outperforms the single pruned tree. Shrinkage added little to the linear models, since they all performed relatively the same, so nonlinear patterns matter more. 

<img width="1154" height="794" alt="DATASCI347 Final Project" src="https://github.com/user-attachments/assets/aeb6c666-ac21-42b5-be7a-d4dc6ccbe840" />

### 3.8 Feature Importance Comparison

There were very similar feature importances between the RF and gradient boosting. Atemp was most important for both, and then hr_17, hr_18, yr, hum, temp, and hr_8 were all in both of the top positions. This could imply that our data has low sensitivity to dedcision tree architecture. 

<img width="428" height="320" alt="DATASCI347 Final Project (1)" src="https://github.com/user-attachments/assets/77b80352-f048-4d0b-ad0a-12e617661032" />
<img width="440" height="320" alt="DATASCI347 Final Project (2)" src="https://github.com/user-attachments/assets/015bf353-8f1d-4bf3-9013-694f5c59c190" />


## 4. Discussion

### 4.1 Key Findings and Comparison with Existing Studies

We found that hour of the day (8 AM, 5 PM, 6 PM) and it being Saturday were the most important calendar features. We also found that good temperature conditions increased bike demand. Comparing with a similar study done on bike sharing in Seoul, (Sathishkumar and Cho, 2020) we got similar results in that temperature and hour of the day were the most important predictors of bike demand. Our results, however, show specifically which hours of the day were most important. One other important feature we found was the year; since our study only used data from 2011-2012, we are cautious to claim that year can be a generalizable predictor of bike demand.  

### 4.2 Limitations and Future Directions

Our study had three limitations and three future directions. First, we used random splitting and cross-validation, which mixed earlier and later hours. As a result, our analysis can't be used for future rental predictions. A potential future direction is using a chronological training/test split, and/or time-based cross-validation.

Second, our data only covers bike rentals in Washington D.C. from 2011 to 2012. So, it may not generalize to other cities or recent trends. Future studies can evaluate models using data from more cities, and more recent time periods.

Lastly, though the data covered the Washington D.C. area, there was no data collected on where exactly bikes were being used. Thus, we cannot make any conclusions on bike-station necessity in different D.C. locations. A future direction could be to track data on bike location. Specifically, two new variables could be added: (1) start location, and (2) destination.

## 5. Conclusion

The goal of this study was to determine how much various calendar and weather factors affected hourly bike demand. We examined a dataset from the UC Irvine Machine Learning Repository, which was made up of Capital Bikeshare's data from 2011-2012 in the Washington D.C. Area. Throughout the project, we compared a total of 7 regression methods: ordinary least squares, ridge regression, lasso regression, regression trees, random forests, gradient boosting, and XGBoost. We found that boosting models performed the best, as they produced the best error metrics. Additionally, our results showed that rental bike demand was highest during rush hour periods (8 AM, 5 PM, and 6 PM) as well as during comfortable temperature conditions.

## 6. References

- [Sathishkumar and Cho (2020). A Rule-Based Model for Seoul Bike Sharing Demand Prediction Using Weather Data.](https://doi.org/10.1080/22797254.2020.1725789)
- [UCI Machine Learning Repository. Bike Sharing Dataset.](https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset)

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

- Sumaya Abdi: Implementation of Random Forest.
- Caden Carver-Longley: Implementation of Gradient Boosting and XGBoost.
- Jennifer Gu: Implementation of Regression Trees.
- Eika Zhou: Implementation of OLS, Ridge/Lasso, and GitHub repository setup.

All four authors contributed equally to the presentation, README documentation, and discussions on methodology and implementation throughout the project.

### 8.2 AI Usage Statement

ChatGPT. Request: Suggest preprocessing methods, draft portions of the plotting code, help debug, and revise prose. Use: Dummy encoding, plotting code, and documentation. Check: We ran all code ourselves, inspected the outputs, and interpreted the results.
