# ChurnGuard — Customer Churn Prediction

A machine learning web app that predicts whether a telecom customer is likely to cancel their service. Built with an ensemble of Logistic Regression and Random Forest models, deployed with an interactive Streamlit interface.

## Live Demo
[View the app here](https://awab-churnguard.streamlit.app)

## What It Does
- Accepts 20 customer attributes as input including contract type, tenure, and billing details
- Runs predictions through two trained ML models simultaneously
- Returns an ensemble churn probability score with a risk classification
- Visualizes the top 10 features driving the prediction using Random Forest feature importance

## Model Performance
- Logistic Regression: 81.7% accuracy
- Random Forest: 79.6% accuracy
- Ensemble average used for final prediction

## Tech Stack
- Python
- Pandas (data cleaning and feature engineering)
- Scikit-learn (Logistic Regression, Random Forest, train/test split, evaluation)
- Plotly (feature importance visualization)
- Streamlit (web app deployment)
- Pickle (model serialization)

## Dataset
IBM Telco Customer Churn dataset, 7,043 customer records, 20 features. Available on Kaggle.

## How It Works
1. Raw data loaded and cleaned with Pandas
2. TotalCharges converted from string to float
3. Categorical variables encoded as integers
4. Data split 80/20 into training and test sets
5. Logistic Regression and Random Forest trained on training set
6. Models evaluated on test set and saved as pickle files
7. Streamlit app loads saved models and serves real-time predictions

## Run It Yourself
Clone the repo and install dependencies:
pip install -r requirements.txt

Train the models (first time only):
py model.py

Launch the app:
streamlit run app.py