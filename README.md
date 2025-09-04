# house-price-prediction-ml
A machine learning pipeline for house price prediction using Scikit-Learn. Handles data cleaning, feature engineering, and model tuning with RandomForest. [Work in Progress]

# House Price Prediction Model
A machine learning project built with Scikit-Learn to predict house sale prices. This project demonstrates a full backend workflow for a regression problem, including data exploration, preprocessing, feature engineering, model training with hyperparameter tuning, and model evaluation.

Note: This is a work-in-progress project primarily designed for learning and experimentation. The code is functional but can be improved and extended.

## Project Overview
This script takes training and testing datasets (in CSV or Excel format), processes them, trains a RandomForestRegressor model, and outputs performance metrics. It handles common data challenges like missing values and categorical variables.

## Features
Data Loading: Supports both .csv (with ';' separator) and .xlsx files.

Exploratory Data Analysis (EDA): Includes automatic generation of distribution plots and a correlation heatmap.

## Data Preprocessing:

Handles missing values using mean imputation.

Encodes categorical features using Label Encoding.

Performs feature scaling with StandardScaler.

Feature Engineering: Creates a new feature Total_Living_Area from existing features (GrLivArea + TotalBsmtSF).

Model Training: Uses a RandomForestRegressor and performs hyperparameter tuning using GridSearchCV.

Model Evaluation: Reports key regression metrics: Mean Squared Error (MSE), Mean Absolute Error (MAE), and R² Score.

Model Persistence: Saves the trained best model to a model.pkl file for future use.

## Tech Stack
Language: Python 3

## Libraries: Pandas, NumPy, Scikit-Learn, Matplotlib, Seaborn, Pickle

## Usage
Prepare your data: Ensure your training data has a target column named 'SalePrice'.

Run the script: Execute the Python file in your terminal or IDE.

Provide file paths: When prompted, enter the full path to your training and test files.


Veuillez entrer le chemin du fichier de formation (Excel ou CSV) : /path/to/train/data.csv
Veuillez entrer le chemin du fichier de test (Excel ou CSV) : /path/to/test/data.csv
Review output: The script will print metrics and save the best model as model.pkl.

## Dataset
This model is designed to work with the House Prices: Advanced Regression Techniques dataset from Kaggle.

To run this code:

Download the dataset from the link above (you will need a free Kaggle account).

Place the files (train.csv and test.csv) in a folder on your computer.

When you run the script, provide the full path to these files when prompted.

Code Structure (Brief)
The main script follows a linear ML pipeline:

Input and load data.

Perform basic EDA and visualization.

Impute missing values.

Engineer new features.

Encode categorical variables.

Split data, scale features, and train model.

Tune hyperparameters with GridSearch.

Evaluate the best model and save it.

## Possible Improvements & Future Work
This project is a solid foundation. Here are ways it could be extended:

More Robust Preprocessing: Implement more sophisticated handling of missing values and outliers.

Advanced Feature Engineering: Explore and create more informative features.

Categorical Encoding: Use One-Hot Encoding or Target Encoding instead of Label Encoding for nominal categories.

Model Experimentation: Test other algorithms like Gradient Boosting (XGBoost, LightGBM) or Stacking models.

Cross-Validation: Integrate more robust cross-validation strategies.

Logging & Configuration: Replace input() statements with a configuration file (e.g., config.yaml) or command-line arguments (using argparse).

Unit Tests: Write tests for critical functions like feature engineering and preprocessing.

Dataset
This model is designed to work with datasets similar to the classic House Prices: Advanced Regression Techniques dataset on Kaggle. Please ensure your data is in a compatible format.

License
This project is open source and available under the MIT License.
