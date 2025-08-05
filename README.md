# Heart Disease Prediction App

A Streamlit web application that predicts the likelihood of heart disease based on physical features using a logistic regression model.

## Features

- **Interactive Prediction**: Input patient data and get heart disease predictions
- **Data Visualization**: Explore the dataset with interactive charts
- **Model Performance**: View accuracy metrics and feature importance
- **User-Friendly Interface**: Clean, modern UI with intuitive navigation

## Installation

1. Clone or download this repository
2. Install the required dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

1. Make sure you have the `heart.csv` file in the same directory as `app.py`
2. Run the Streamlit app:
   ```bash
   streamlit run app.py
   ```
3. Open your web browser and navigate to the URL shown in the terminal (usually http://localhost:8501)

## App Pages

- **🏠 Home**: Overview and introduction to the app
- **📊 Data Overview**: Explore the dataset with visualizations
- **🤖 Prediction**: Input patient data and get predictions
- **📈 Model Performance**: View model metrics and feature importance

## Model Information

The app uses a Logistic Regression model trained on the Heart Disease dataset with the following features:
- Age, Sex, Chest Pain Type
- Resting Blood Pressure, Cholesterol
- Fasting Blood Sugar, Resting ECG
- Max Heart Rate, Exercise Angina
- ST Depression, Slope, Major Vessels, Thalassemia

## Data Source

The dataset is from the UCI Machine Learning Repository:
https://archive.ics.uci.edu/ml/datasets/Heart+Disease

## Deployment

This app can be deployed on platforms like:
- Streamlit Cloud
- Heroku
- AWS
- Google Cloud Platform

For deployment, ensure all files (`app.py`, `requirements.txt`, `heart.csv`) are included in your deployment package. 