# Sales Prediction Analysis

This repository implements sales forecasting using retail location data from `sales-data.csv`. The analysis covers exploratory data analysis, linear modeling with cross-validation, Random Forest prediction, and location ranking for business expansion decisions.

## Project Overview

The project processes daily sales data across multiple store locations, applying IQR outlier removal and comparing top 20% vs bottom 20% sales days. Models predict daily sales and rank candidate locations (`candidate-location.csv`) by estimated annual revenue, outperforming human selection by substantial margins.

## Key Components

- **Data Cleaning**: IQR outlier removal (temperature, distance, sales); ~X% observations dropped.
- **EDA**: Loess non-parametric fits, weekday/weekend patterns by building type, categorical distributions.
- **Statistical Tests**: T-tests comparing top/bottom sales quantiles across 7 features (dummy-coded).
- **Modeling**: 10-fold CV linear regression (RMSE benchmark), Random Forest (200 trees, impurity importance).
- **Business Application**: Top-3 location ranking, model vs human selection profit comparison.

## Requirements

- R 4.0+
- Core: `tidyverse`, `ggplot2`, `GGally`, `scales`
- Modeling: `caret`, `randomForest`, `ranger`
- Tables: `kableExtra`, `fastDummies`

Install via:
```r
install.packages(c("tidyverse", "caret", "randomForest", "ranger", "kableExtra", "fastDummies"))
```

## Usage

1. Place `sales-data.csv` and `candidate-location.csv` in repository root.
2. Run: `rmarkdown::render("prediction-demo.Rmd")`.
3. Outputs include pair plots, residual histograms, feature importance, top location tables.

## Results Structure

| Analysis | Output Description |
|----------|-------------------|
| Data Distributions | 4-panel histogram (post-outlier removal) |
| Non-parametric Fits | Loess curves by building type (5% sample) |
| Sales Group Comparison | Summary table with t-tests (means, SDs, p-values) |
| Model Residuals | Histograms for LM vs Random Forest |
| Location Ranking | Top-3 candidates by predicted annual sales |
| Profit Comparison | Model vs human selection (top 300 locations) |

Seed: 42 (sampling/CV); top 20% vs bottom 20% quantile analysis. 

## Code Highlights

**Outlier removal**:
```r
remove_outliers <- function(x) {
  q1 <- quantile(x, 0.25, na.rm = TRUE)
  q3 <- quantile(x, 0.75, na.rm = TRUE)
  x >= (q1 - 1.5 * (q3 - q1)) & x <= (q3 + 1.5 * (q3 - q1))
}
```

**Cross-validated linear model**:
```r
lm_cv <- train(sales ~ ., data = df, method = "lm", 
               trControl = trainControl(method = "cv", number = 10))
lm_cv$results$RMSE^2  # Benchmark RMSE
```

**Random Forest prediction**:
```r
rf_model <- ranger(sales ~ ., data = df, num.trees = 200, importance = "impurity")
future_df$predicted_sales <- predict(rf_model, future_df)$predictions
```

**Business ranking**:
```r
future_df <- future_df |> mutate(predicted_year_sales = predicted_sales * 365)
top3 <- future_df |> arrange(desc(predicted_year_sales)) |> slice(1:3)
```



## Key Findings

- Building type, weekend effects, temperature strongest sales drivers.
- Random Forest residuals more symmetric than linear model.
- Model-selected top 300 locations substantially outperform human ranking.
- Clear actionable insights for location expansion strategy.

## Limitations

- Requires proprietary CSV data (not included).
- Assumes stationarity across time periods.
- No temporal train-test split or validation.
- Fixed model hyperparameters (no grid search).

## Author

Ting-Ying Lai  
National Taiwan University  
Data Science & Predictive Analytics Portfolio
