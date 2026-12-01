# Machine Learning-Based Prediction of Heat Transfer Coefficient in Micro-channel Flow Boiling

## 1. Project Overview

This project investigates the prediction of heat transfer coefficient in micro-channel flow boiling using machine learning methods.

The objective is to examine whether experimental operating conditions can be used to predict the heat transfer coefficient and to evaluate model performance under different validation strategies.

## 2. Research Question

Can machine learning models predict the heat transfer coefficient from refrigerant properties and experimental operating conditions?

How does model performance change when the test data come from previously unseen experimental sources?

## 3. Dataset

The project uses an authorised experimental heat transfer dataset.

The original dataset is not included in this repository due to data governance requirements.

Create a local data folder and place the authorised Excel file at:

`data/boiling_data.xlsx`

The main program reads the `All_Data` worksheet.

## 4. Input Features and Target

The input features include:

- Refrigerant
- Saturation temperature
- Saturation pressure
- Mass flux
- Heat flux
- Hydraulic diameter
- Vapour quality

The prediction target is:

`h_W_m2K` — heat transfer coefficient.

The experimental source identifier is used for grouped validation rather than as a predictive input feature.

## 5. Models

Two regression models are implemented:

- Linear Regression: baseline model
- Random Forest Regressor: nonlinear machine learning model

## 6. Evaluation Strategy

The project uses two validation strategies:

1. Random split: evaluates performance on randomly selected test samples.
2. Source-based grouped split: separates experimental sources between training and testing data to examine generalisation to unseen sources.

The evaluation metrics are:

- R-squared (R2)
- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- Mean Absolute Percentage Error (MAPE)

## 7. Experimental Results

### Random Split

| Model | R2 | MAE | RMSE | MAPE (%) |
|---|---:|---:|---:|---:|
| Linear Regression | 0.539 | 3069.155 | 4483.078 | 44.915 |
| Random Forest | 0.957 | 699.960 | 1368.080 | 8.997 |

### Source-based Grouped Split

| Model | R2 | MAE | RMSE | MAPE (%) |
|---|---:|---:|---:|---:|
| Linear Regression | 0.297 | 5077.444 | 7343.677 | 39.172 |
| Random Forest | -0.151 | 6087.692 | 9395.776 | 37.753 |

### Discussion

Random Forest performs substantially better than Linear Regression under random splitting.

However, its R2 decreases to -0.151 under source-based grouped validation. This indicates that the model does not generalise reliably to unseen experimental sources under the current setup.

Therefore, random-split performance alone may overestimate the model's predictive ability on new experimental sources.

## 8. Project Structure

The GitHub repository contains the following files:

- `main.py`: Main Python program for data processing, model training and evaluation
- `heat_transfer_analysis.ipynb`: Jupyter Notebook for data analysis and visualisation
- `feature_importance.csv` and `feature_importance.png`: Feature importance results
- `grouped_feature_importance.csv` and `grouped_feature_importance.png`: Feature importance under grouped validation
- `random_split_results.csv`: Random split evaluation results
- `grouped_split_results.csv`: Grouped split evaluation results
- `model_comparison_results.csv`: Model performance comparison
- `prediction_plot.png`: Prediction results visualisation
- `grouped_validation_plot.png`: Grouped validation visualisation
- `residual_analysis.png`: Residual analysis
- `refrigerant_generalisation_analysis.csv`: Refrigerant generalisation analysis
- `source_sheet_error_analysis.csv`: Prediction error analysis by source sheet
- `requirements.txt`: Required Python packages
- `.gitignore`: Files excluded from version control

The original dataset is stored locally and is not included in the public repository.

## 9. Installation

Install the required packages:

```bash
pip install -r requirements.txt
```

## 10. Usage

1. Download or clone this repository.
2. Install the required Python packages:

   `pip install -r requirements.txt`

3. Place the authorised dataset in the local data folder:

   `data/boiling_data.xlsx`

4. Run the main program from the project root directory:

   `python main.py`

The program performs data preparation, model training, evaluation and result generation.

## 11. Reproducibility

The main program provides a reproducible workflow for data loading, preprocessing, model training, validation and evaluation.

The dataset must be obtained independently under the applicable access conditions.

## 12. Data Governance

The original dataset is excluded from this repository.

Users must ensure that they have permission to access and analyse the dataset. Raw or restricted data must not be redistributed or uploaded to an unauthorised public platform.
