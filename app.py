import streamlit as st
import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# Set page config
st.set_page_config(
    page_title="Heart Disease Prediction App",
    page_icon="❤️",
    layout="wide"
)

# Title and description
st.title("❤️ Heart Disease Prediction App")
st.markdown("""
This app predicts the likelihood of heart disease based on physical features of a patient.
The model uses logistic regression trained on the Heart Disease dataset.
""")

# Load and prepare data
@st.cache_data
def load_data():
    """Load the heart disease dataset"""
    try:
        df = pd.read_csv('heart.csv')
        return df
    except FileNotFoundError:
        st.error("heart.csv file not found. Please ensure the data file is in the same directory as this app.")
        return None

# Train model
@st.cache_resource
def train_model(df):
    """Train the logistic regression model"""
    if df is None:
        return None, None, None
    
    X = df.drop('target', axis=1)
    y = df['target']
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
    
    # Scale features
    scaler = StandardScaler()
    scaled_x_train = scaler.fit_transform(X_train)
    scaled_x_test = scaler.transform(X_test)
    
    # Train model
    model = LogisticRegression(random_state=42)
    model.fit(scaled_x_train, y_train)
    
    return model, scaler, X.columns.tolist()

# Load data and train model
df = load_data()
model, scaler, feature_names = train_model(df)

if df is not None and model is not None:
    # Sidebar for navigation
    page = st.sidebar.selectbox(
        "Choose a page",
        ["🏠 Home", "📊 Data Overview", "🤖 Prediction", "📈 Model Performance"]
    )
    
    if page == "🏠 Home":
        st.header("Welcome to Heart Disease Prediction")
        st.markdown("""
        ### About this App
        This application uses machine learning to predict the likelihood of heart disease based on various physical features.
        
        ### Features Used for Prediction:
        - **Age**: Patient's age in years
        - **Sex**: Gender (1 = male, 0 = female)
        - **Chest Pain Type**: Type of chest pain (0-3)
        - **Resting Blood Pressure**: Blood pressure in mm Hg
        - **Cholesterol**: Serum cholesterol in mg/dl
        - **Fasting Blood Sugar**: > 120 mg/dl (1 = true, 0 = false)
        - **Resting ECG**: Electrocardiographic results (0-2)
        - **Max Heart Rate**: Maximum heart rate achieved
        - **Exercise Angina**: Exercise induced angina (1 = yes, 0 = no)
        - **Old Peak**: ST depression induced by exercise relative to rest
        - **Slope**: Slope of peak exercise ST segment
        - **Major Vessels**: Number of major vessels colored by fluoroscopy (0-3)
        - **Thal**: Thalassemia (3 = normal, 6 = fixed defect, 7 = reversible defect)
        
        ### How to Use:
        1. Go to the **Prediction** page to input patient data
        2. View the **Data Overview** to understand the dataset
        3. Check **Model Performance** to see how well the model performs
        """)
        
        # Show dataset info
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Dataset Information")
            st.write(f"**Total Records:** {len(df)}")
            st.write(f"**Features:** {len(df.columns) - 1}")
            st.write(f"**Target Classes:** {df['target'].unique()}")
        
        with col2:
            st.subheader("Target Distribution")
            target_counts = df['target'].value_counts()
            fig = px.pie(values=target_counts.values, names=['No Heart Disease', 'Heart Disease'], 
                        title="Heart Disease Distribution")
            st.plotly_chart(fig, use_container_width=True)
    
    elif page == "📊 Data Overview":
        st.header("Data Overview")
        
        # Show first few rows
        st.subheader("First 5 Rows of Data")
        st.dataframe(df.head())
        
        # Statistical summary
        st.subheader("Statistical Summary")
        st.dataframe(df.describe())
        
        # Correlation heatmap
        st.subheader("Feature Correlation Heatmap")
        corr_matrix = df.corr()
        fig = px.imshow(corr_matrix, 
                       text_auto=True, 
                       aspect="auto",
                       title="Correlation Matrix")
        st.plotly_chart(fig, use_container_width=True)
        
        # Feature distributions
        st.subheader("Feature Distributions")
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        selected_col = st.selectbox("Select a feature to view distribution:", numeric_cols)
        
        fig = px.histogram(df, x=selected_col, color='target', 
                          title=f"Distribution of {selected_col} by Heart Disease Status",
                          labels={'target': 'Heart Disease'})
        st.plotly_chart(fig, use_container_width=True)
    
    elif page == "🤖 Prediction":
        st.header("Heart Disease Prediction")
        
        # Create input form
        st.subheader("Enter Patient Information")
        
        col1, col2 = st.columns(2)
        
        with col1:
            age = st.number_input("Age", min_value=20, max_value=100, value=50)
            sex = st.selectbox("Sex", options=[0, 1], format_func=lambda x: "Female" if x == 0 else "Male")
            cp = st.selectbox("Chest Pain Type", options=[0, 1, 2, 3], 
                             format_func=lambda x: ["Typical angina", "Atypical angina", "Non-anginal pain", "Asymptomatic"][x])
            trestbps = st.number_input("Resting Blood Pressure (mm Hg)", min_value=90, max_value=200, value=120)
            chol = st.number_input("Cholesterol (mg/dl)", min_value=100, max_value=600, value=200)
            fbs = st.selectbox("Fasting Blood Sugar > 120 mg/dl", options=[0, 1], 
                              format_func=lambda x: "No" if x == 0 else "Yes")
        
        with col2:
            restecg = st.selectbox("Resting ECG", options=[0, 1, 2], 
                                  format_func=lambda x: ["Normal", "ST-T wave abnormality", "Left ventricular hypertrophy"][x])
            thalach = st.number_input("Max Heart Rate", min_value=60, max_value=202, value=150)
            exang = st.selectbox("Exercise Induced Angina", options=[0, 1], 
                                format_func=lambda x: "No" if x == 0 else "Yes")
            oldpeak = st.number_input("ST Depression", min_value=0.0, max_value=6.0, value=0.0, step=0.1)
            slope = st.selectbox("Slope of Peak Exercise ST", options=[0, 1, 2], 
                                format_func=lambda x: ["Upsloping", "Flat", "Downsloping"][x])
            ca = st.selectbox("Number of Major Vessels", options=[0, 1, 2, 3])
            thal = st.selectbox("Thalassemia", options=[3, 6, 7], 
                               format_func=lambda x: {3: "Normal", 6: "Fixed defect", 7: "Reversible defect"}[x])
        
        # Make prediction
        if st.button("Predict Heart Disease", type="primary"):
            # Prepare input data
            patient_data = np.array([age, sex, cp, trestbps, chol, fbs, restecg, thalach, exang, oldpeak, slope, ca, thal]).reshape(1, -1)
            
            # Scale the data
            scaled_patient = scaler.transform(patient_data)
            
            # Make prediction
            prediction = model.predict(scaled_patient)[0]
            probability = model.predict_proba(scaled_patient)[0]
            
            # Display results
            st.subheader("Prediction Results")
            
            col1, col2 = st.columns(2)
            
            with col1:
                if prediction == 1:
                    st.error("⚠️ **HIGH RISK** - Heart Disease Detected")
                else:
                    st.success("✅ **LOW RISK** - No Heart Disease Detected")
                
                st.metric("Probability of Heart Disease", f"{probability[1]:.2%}")
            
            with col2:
                # Create probability bar chart
                fig = go.Figure(data=[
                    go.Bar(x=['No Heart Disease', 'Heart Disease'], 
                           y=[probability[0], probability[1]],
                           marker_color=['green', 'red'])
                ])
                fig.update_layout(title="Prediction Probabilities", 
                                yaxis_title="Probability",
                                height=300)
                st.plotly_chart(fig, use_container_width=True)
            
            # Show confidence level
            confidence = max(probability)
            if confidence >= 0.8:
                confidence_text = "Very High"
                confidence_color = "green"
            elif confidence >= 0.6:
                confidence_text = "High"
                confidence_color = "orange"
            else:
                confidence_text = "Low"
                confidence_color = "red"
            
            st.info(f"**Model Confidence:** {confidence_text} ({confidence:.2%})")
    
    elif page == "📈 Model Performance":
        st.header("Model Performance")
        
        # Retrain model on full dataset for performance metrics
        X = df.drop('target', axis=1)
        y = df['target']
        
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
        scaler_full = StandardScaler()
        scaled_x_train = scaler_full.fit_transform(X_train)
        scaled_x_test = scaler_full.transform(X_test)
        
        model_full = LogisticRegression(random_state=42)
        model_full.fit(scaled_x_train, y_train)
        
        # Calculate metrics
        y_pred = model_full.predict(scaled_x_test)
        y_pred_proba = model_full.predict_proba(scaled_x_test)
        
        from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
        
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred)
        recall = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        
        # Display metrics
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Accuracy", f"{accuracy:.3f}")
        with col2:
            st.metric("Precision", f"{precision:.3f}")
        with col3:
            st.metric("Recall", f"{recall:.3f}")
        with col4:
            st.metric("F1-Score", f"{f1:.3f}")
        
        # Confusion matrix
        st.subheader("Confusion Matrix")
        cm = confusion_matrix(y_test, y_pred)
        
        fig = px.imshow(cm, 
                        text_auto=True,
                        aspect="auto",
                        title="Confusion Matrix",
                        labels=dict(x="Predicted", y="Actual", color="Count"))
        fig.update_xaxes(ticktext=["No Heart Disease", "Heart Disease"], tickvals=[0, 1])
        fig.update_yaxes(ticktext=["No Heart Disease", "Heart Disease"], tickvals=[0, 1])
        st.plotly_chart(fig, use_container_width=True)
        
        # Feature importance
        st.subheader("Feature Importance")
        feature_importance = pd.DataFrame({
            'Feature': feature_names,
            'Coefficient': model_full.coef_[0]
        }).sort_values('Coefficient', key=abs, ascending=False)
        
        fig = px.bar(feature_importance, x='Coefficient', y='Feature', 
                     orientation='h',
                     title="Feature Importance (Logistic Regression Coefficients)")
        st.plotly_chart(fig, use_container_width=True)

else:
    st.error("Unable to load data or train model. Please check if the heart.csv file is available.") 