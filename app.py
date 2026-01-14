import streamlit as st
import pickle
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime
import json
import os

# Page configuration
st.set_page_config(
    page_title="Loan Approval Predictor",
    page_icon="💰",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for professional styling
st.markdown("""
    <style>
    .main-header {
        font-size: 3rem;
        font-weight: 700;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 1rem;
    }
    .sub-header {
        font-size: 1.2rem;
        color: #666;
        text-align: center;
        margin-bottom: 2rem;
    }
    .prediction-box {
        padding: 2rem;
        border-radius: 10px;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        text-align: center;
        margin: 2rem 0;
    }
    .approved {
        background: linear-gradient(135deg, #11998e 0%, #38ef7d 100%);
    }
    .rejected {
        background: linear-gradient(135deg, #eb3349 0%, #f45c43 100%);
    }
    .metric-card {
        background: #f0f2f6;
        padding: 1.5rem;
        border-radius: 10px;
        border-left: 4px solid #1f77b4;
    }
    .stButton>button {
        width: 100%;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        font-weight: 600;
        border: none;
        padding: 0.75rem;
        border-radius: 5px;
    }
    .stButton>button:hover {
        background: linear-gradient(135deg, #764ba2 0%, #667eea 100%);
    }
    </style>
""", unsafe_allow_html=True)

# Load model
@st.cache_resource
def load_model():
    try:
        with open('loan_model.pkl', 'rb') as f:
            model = pickle.load(f)
        return model
    except FileNotFoundError:
        st.error("Model file 'loan_model.pkl' not found. Please ensure the model file is in the same directory.")
        return None

# Initialize session state
if 'predictions_history' not in st.session_state:
    st.session_state.predictions_history = []

if 'model' not in st.session_state:
    st.session_state.model = load_model()

# Feature encoding mappings
GENDER_MAP = {'Male': 1, 'Female': 0}
MARRIED_MAP = {'Yes': 1, 'No': 0}
EDUCATION_MAP = {'Graduate': 1, 'Not Graduate': 0}
SELF_EMPLOYED_MAP = {'Yes': 1, 'No': 0}
PROPERTY_AREA_MAP = {'Rural': 0, 'Semiurban': 1, 'Urban': 2}

def encode_features(data):
    """Encode categorical features to match training data format"""
    encoded = data.copy()
    encoded['Gender'] = encoded['Gender'].map(GENDER_MAP)
    encoded['Married'] = encoded['Married'].map(MARRIED_MAP)
    encoded['Education'] = encoded['Education'].map(EDUCATION_MAP)
    encoded['Self_Employed'] = encoded['Self_Employed'].map(SELF_EMPLOYED_MAP)
    encoded['Property_Area'] = encoded['Property_Area'].map(PROPERTY_AREA_MAP)
    
    # Handle Dependents: 3+ should be 4
    if 'Dependents' in encoded.columns:
        encoded['Dependents'] = encoded['Dependents'].replace('3+', 4)
        encoded['Dependents'] = pd.to_numeric(encoded['Dependents'], errors='coerce')
    
    return encoded

def predict_loan(model, features):
    """Make loan prediction"""
    try:
        # Ensure correct feature order
        feature_order = ['Gender', 'Married', 'Dependents', 'Education', 'Self_Employed',
                        'ApplicantIncome', 'CoapplicantIncome', 'LoanAmount', 
                        'Loan_Amount_Term', 'Credit_History', 'Property_Area']
        
        # Create DataFrame with correct order
        input_df = pd.DataFrame([features], columns=feature_order)
        
        # Make prediction
        prediction = model.predict(input_df)[0]
        
        # Get prediction probability if available
        if hasattr(model, 'predict_proba'):
            proba = model.predict_proba(input_df)[0]
            probability = proba[1] if len(proba) > 1 else proba[0]
        else:
            # For SVM, we can't get probabilities directly, so we'll use decision function
            if hasattr(model, 'decision_function'):
                decision = model.decision_function(input_df)[0]
                # Normalize decision function to approximate probability
                probability = 1 / (1 + np.exp(-decision))
            else:
                probability = 0.5  # Default if no probability available
        
        return prediction, probability
    except Exception as e:
        st.error(f"Error making prediction: {str(e)}")
        return None, None

def calculate_loan_metrics(features):
    """Calculate additional loan metrics"""
    total_income = features['ApplicantIncome'] + features['CoapplicantIncome']
    loan_amount = features['LoanAmount']
    loan_term = features['Loan_Amount_Term']
    
    # Monthly EMI calculation (simplified)
    if loan_term > 0 and loan_amount > 0:
        # Assuming 8% annual interest rate
        monthly_rate = 0.08 / 12
        emi = loan_amount * (monthly_rate * (1 + monthly_rate)**loan_term) / ((1 + monthly_rate)**loan_term - 1)
    else:
        emi = 0
    
    # Debt-to-income ratio
    dti = (emi / total_income * 100) if total_income > 0 else 0
    
    # Loan-to-income ratio
    lti = (loan_amount / total_income * 100) if total_income > 0 else 0
    
    return {
        'total_income': total_income,
        'monthly_emi': emi,
        'debt_to_income': dti,
        'loan_to_income': lti
    }

# Main App
def main():
    # Header
    st.markdown('<h1 class="main-header">💰 Loan Approval Predictor</h1>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">AI-Powered Loan Eligibility Assessment System</p>', unsafe_allow_html=True)
    
    # Sidebar Navigation
    st.sidebar.title("Navigation")
    page = st.sidebar.radio("Choose a page", 
                           ["🏠 Single Prediction", "📊 Batch Prediction", 
                            "🔍 What-If Analysis", "📈 Prediction History", 
                            "📋 Model Information"])
    
    if st.session_state.model is None:
        st.error("Please ensure loan_model.pkl is available in the current directory.")
        return
    
    if page == "🏠 Single Prediction":
        single_prediction_page()
    elif page == "📊 Batch Prediction":
        batch_prediction_page()
    elif page == "🔍 What-If Analysis":
        whatif_analysis_page()
    elif page == "📈 Prediction History":
        prediction_history_page()
    elif page == "📋 Model Information":
        model_info_page()

def single_prediction_page():
    st.header("📝 Loan Application Form")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Personal Information")
        gender = st.selectbox("Gender", ['Male', 'Female'], key='gender')
        married = st.selectbox("Marital Status", ['Yes', 'No'], key='married')
        dependents = st.selectbox("Number of Dependents", ['0', '1', '2', '3+'], key='dependents')
        education = st.selectbox("Education", ['Graduate', 'Not Graduate'], key='education')
        self_employed = st.selectbox("Self Employed", ['Yes', 'No'], key='self_employed')
    
    with col2:
        st.subheader("Financial Information")
        applicant_income = st.number_input("Applicant Income (₹)", min_value=0, value=5000, step=100, key='app_income')
        coapplicant_income = st.number_input("Coapplicant Income (₹)", min_value=0.0, value=0.0, step=100.0, key='coapp_income')
        loan_amount = st.number_input("Loan Amount (₹)", min_value=0, value=100, step=10, key='loan_amount')
        loan_term = st.number_input("Loan Amount Term (months)", min_value=0, value=360, step=12, key='loan_term')
        credit_history = st.selectbox("Credit History", [1.0, 0.0], format_func=lambda x: "Yes" if x == 1.0 else "No", key='credit')
        property_area = st.selectbox("Property Area", ['Rural', 'Semiurban', 'Urban'], key='property')
    
    # Calculate and display metrics
    st.subheader("📊 Financial Metrics")
    metrics_col1, metrics_col2, metrics_col3, metrics_col4 = st.columns(4)
    
    features_dict = {
        'ApplicantIncome': applicant_income,
        'CoapplicantIncome': coapplicant_income,
        'LoanAmount': loan_amount,
        'Loan_Amount_Term': loan_term
    }
    
    loan_metrics = calculate_loan_metrics(features_dict)
    
    with metrics_col1:
        st.metric("Total Income", f"₹{loan_metrics['total_income']:,.0f}")
    with metrics_col2:
        st.metric("Monthly EMI", f"₹{loan_metrics['monthly_emi']:,.0f}")
    with metrics_col3:
        st.metric("Debt-to-Income", f"{loan_metrics['debt_to_income']:.1f}%")
    with metrics_col4:
        st.metric("Loan-to-Income", f"{loan_metrics['loan_to_income']:.1f}%")
    
    # Prediction button
    if st.button("🔮 Predict Loan Approval", type="primary"):
        # Prepare features
        dependents_val = 4 if dependents == '3+' else int(dependents)
        
        features = {
            'Gender': GENDER_MAP[gender],
            'Married': MARRIED_MAP[married],
            'Dependents': dependents_val,
            'Education': EDUCATION_MAP[education],
            'Self_Employed': SELF_EMPLOYED_MAP[self_employed],
            'ApplicantIncome': applicant_income,
            'CoapplicantIncome': coapplicant_income,
            'LoanAmount': loan_amount,
            'Loan_Amount_Term': loan_term,
            'Credit_History': credit_history,
            'Property_Area': PROPERTY_AREA_MAP[property_area]
        }
        
        # Make prediction
        prediction, probability = predict_loan(st.session_state.model, features)
        
        if prediction is not None:
            # Display result
            result_class = "approved" if prediction == 1 else "rejected"
            result_text = "✅ APPROVED" if prediction == 1 else "❌ REJECTED"
            result_prob = probability * 100 if prediction == 1 else (1 - probability) * 100
            
            st.markdown(f"""
                <div class="prediction-box {result_class}">
                    <h2 style="font-size: 2.5rem; margin: 0;">{result_text}</h2>
                    <p style="font-size: 1.5rem; margin-top: 1rem;">Confidence: {result_prob:.1f}%</p>
                </div>
            """, unsafe_allow_html=True)
            
            # Probability visualization
            fig = go.Figure()
            fig.add_trace(go.Bar(
                x=['Approved', 'Rejected'],
                y=[probability * 100, (1 - probability) * 100],
                marker_color=['#38ef7d', '#f45c43'],
                text=[f"{probability * 100:.1f}%", f"{(1 - probability) * 100:.1f}%"],
                textposition='auto',
            ))
            fig.update_layout(
                title="Prediction Probability Distribution",
                xaxis_title="Outcome",
                yaxis_title="Probability (%)",
                height=400
            )
            st.plotly_chart(fig, use_container_width=True)
            
            # Risk factors
            st.subheader("⚠️ Risk Assessment")
            risk_factors = []
            if credit_history == 0.0:
                risk_factors.append("❌ No credit history - High risk")
            if loan_metrics['debt_to_income'] > 40:
                risk_factors.append(f"⚠️ High debt-to-income ratio ({loan_metrics['debt_to_income']:.1f}%)")
            if loan_metrics['loan_to_income'] > 500:
                risk_factors.append(f"⚠️ Very high loan-to-income ratio ({loan_metrics['loan_to_income']:.1f}%)")
            if applicant_income < 3000:
                risk_factors.append("⚠️ Low applicant income")
            if education == 'Not Graduate':
                risk_factors.append("⚠️ Not a graduate")
            
            if risk_factors:
                for factor in risk_factors:
                    st.warning(factor)
            else:
                st.success("✅ No major risk factors identified")
            
            # Save to history
            prediction_record = {
                'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                'prediction': 'Approved' if prediction == 1 else 'Rejected',
                'probability': result_prob,
                'features': features.copy(),
                'metrics': loan_metrics
            }
            st.session_state.predictions_history.append(prediction_record)

def batch_prediction_page():
    st.header("📊 Batch Prediction")
    st.markdown("Upload a CSV file with loan applications to get predictions for multiple applicants.")
    
    # Sample CSV template
    sample_data = {
        'Gender': ['Male', 'Female'],
        'Married': ['Yes', 'No'],
        'Dependents': ['0', '1'],
        'Education': ['Graduate', 'Graduate'],
        'Self_Employed': ['No', 'Yes'],
        'ApplicantIncome': [5000, 6000],
        'CoapplicantIncome': [0.0, 2000.0],
        'LoanAmount': [100, 150],
        'Loan_Amount_Term': [360, 360],
        'Credit_History': [1.0, 1.0],
        'Property_Area': ['Urban', 'Rural']
    }
    sample_df = pd.DataFrame(sample_data)
    
    with st.expander("📋 View CSV Template"):
        st.dataframe(sample_df)
        csv = sample_df.to_csv(index=False)
        st.download_button("Download Template", csv, "loan_template.csv", "text/csv")
    
    uploaded_file = st.file_uploader("Upload CSV file", type=['csv'])
    
    if uploaded_file is not None:
        try:
            df = pd.read_csv(uploaded_file)
            st.success(f"✅ Successfully loaded {len(df)} records")
            
            # Display uploaded data
            st.subheader("Uploaded Data Preview")
            st.dataframe(df.head())
            
            if st.button("🚀 Process Batch Predictions"):
                # Encode features
                encoded_df = encode_features(df.copy())
                
                # Prepare features in correct order
                feature_order = ['Gender', 'Married', 'Dependents', 'Education', 'Self_Employed',
                               'ApplicantIncome', 'CoapplicantIncome', 'LoanAmount', 
                               'Loan_Amount_Term', 'Credit_History', 'Property_Area']
                
                # Check if all required columns exist
                missing_cols = [col for col in feature_order if col not in encoded_df.columns]
                if missing_cols:
                    st.error(f"Missing columns: {', '.join(missing_cols)}")
                else:
                    # Make predictions
                    X = encoded_df[feature_order]
                    predictions = st.session_state.model.predict(X)
                    
                    # Get probabilities if available
                    if hasattr(st.session_state.model, 'predict_proba'):
                        probabilities = st.session_state.model.predict_proba(X)[:, 1]
                    elif hasattr(st.session_state.model, 'decision_function'):
                        decisions = st.session_state.model.decision_function(X)
                        probabilities = 1 / (1 + np.exp(-decisions))
                    else:
                        probabilities = [0.5] * len(predictions)
                    
                    # Create results dataframe
                    results_df = df.copy()
                    results_df['Prediction'] = ['Approved' if p == 1 else 'Rejected' for p in predictions]
                    results_df['Confidence'] = [prob * 100 if pred == 1 else (1 - prob) * 100 
                                                for pred, prob in zip(predictions, probabilities)]
                    
                    # Display results
                    st.subheader("📊 Prediction Results")
                    st.dataframe(results_df)
                    
                    # Summary statistics
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        approved_count = sum(predictions == 1)
                        st.metric("Approved", approved_count)
                    with col2:
                        rejected_count = sum(predictions == 0)
                        st.metric("Rejected", rejected_count)
                    with col3:
                        approval_rate = (approved_count / len(predictions)) * 100
                        st.metric("Approval Rate", f"{approval_rate:.1f}%")
                    
                    # Visualization
                    fig = px.pie(
                        values=[approved_count, rejected_count],
                        names=['Approved', 'Rejected'],
                        title="Batch Prediction Results",
                        color_discrete_map={'Approved': '#38ef7d', 'Rejected': '#f45c43'}
                    )
                    st.plotly_chart(fig, use_container_width=True)
                    
                    # Download results
                    csv_results = results_df.to_csv(index=False)
                    st.download_button(
                        "📥 Download Results as CSV",
                        csv_results,
                        "loan_predictions.csv",
                        "text/csv"
                    )
        except Exception as e:
            st.error(f"Error processing file: {str(e)}")

def whatif_analysis_page():
    st.header("🔍 What-If Analysis")
    st.markdown("Explore how different feature values affect loan approval probability.")
    
    # Default values
    default_features = {
        'Gender': 'Male',
        'Married': 'Yes',
        'Dependents': '0',
        'Education': 'Graduate',
        'Self_Employed': 'No',
        'ApplicantIncome': 5000,
        'CoapplicantIncome': 0.0,
        'LoanAmount': 100,
        'Loan_Amount_Term': 360,
        'Credit_History': 1.0,
        'Property_Area': 'Urban'
    }
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Fixed Parameters")
        gender = st.selectbox("Gender", ['Male', 'Female'], index=0, key='whatif_gender')
        married = st.selectbox("Marital Status", ['Yes', 'No'], index=0, key='whatif_married')
        dependents = st.selectbox("Dependents", ['0', '1', '2', '3+'], index=0, key='whatif_dependents')
        education = st.selectbox("Education", ['Graduate', 'Not Graduate'], index=0, key='whatif_education')
        self_employed = st.selectbox("Self Employed", ['Yes', 'No'], index=1, key='whatif_self_employed')
        credit_history = st.selectbox("Credit History", [1.0, 0.0], format_func=lambda x: "Yes" if x == 1.0 else "No", index=0, key='whatif_credit')
        property_area = st.selectbox("Property Area", ['Rural', 'Semiurban', 'Urban'], index=2, key='whatif_property')
    
    with col2:
        st.subheader("Variable Parameters")
        income_range = st.slider("Applicant Income Range (₹)", 1000, 50000, (3000, 15000), step=500, key='income_range')
        coapp_income = st.number_input("Coapplicant Income (₹)", min_value=0.0, value=0.0, step=100.0, key='whatif_coapp')
        loan_amount_range = st.slider("Loan Amount Range (₹)", 10, 1000, (50, 300), step=10, key='loan_range')
        loan_term = st.number_input("Loan Term (months)", min_value=12, value=360, step=12, key='whatif_term')
    
    if st.button("🔬 Run What-If Analysis"):
        # Analyze income impact
        income_values = np.linspace(income_range[0], income_range[1], 20)
        income_probs = []
        
        for income in income_values:
            dependents_val = 4 if dependents == '3+' else int(dependents)
            features = {
                'Gender': GENDER_MAP[gender],
                'Married': MARRIED_MAP[married],
                'Dependents': dependents_val,
                'Education': EDUCATION_MAP[education],
                'Self_Employed': SELF_EMPLOYED_MAP[self_employed],
                'ApplicantIncome': income,
                'CoapplicantIncome': coapp_income,
                'LoanAmount': loan_amount_range[0],
                'Loan_Amount_Term': loan_term,
                'Credit_History': credit_history,
                'Property_Area': PROPERTY_AREA_MAP[property_area]
            }
            _, prob = predict_loan(st.session_state.model, features)
            income_probs.append(prob * 100)
        
        # Analyze loan amount impact
        loan_values = np.linspace(loan_amount_range[0], loan_amount_range[1], 20)
        loan_probs = []
        
        for loan in loan_values:
            dependents_val = 4 if dependents == '3+' else int(dependents)
            features = {
                'Gender': GENDER_MAP[gender],
                'Married': MARRIED_MAP[married],
                'Dependents': dependents_val,
                'Education': EDUCATION_MAP[education],
                'Self_Employed': SELF_EMPLOYED_MAP[self_employed],
                'ApplicantIncome': income_range[0],
                'CoapplicantIncome': coapp_income,
                'LoanAmount': loan,
                'Loan_Amount_Term': loan_term,
                'Credit_History': credit_history,
                'Property_Area': PROPERTY_AREA_MAP[property_area]
            }
            _, prob = predict_loan(st.session_state.model, features)
            loan_probs.append(prob * 100)
        
        # Create visualizations
        col1, col2 = st.columns(2)
        
        with col1:
            fig1 = go.Figure()
            fig1.add_trace(go.Scatter(
                x=income_values,
                y=income_probs,
                mode='lines+markers',
                name='Approval Probability',
                line=dict(color='#667eea', width=3),
                marker=dict(size=8)
            ))
            fig1.add_hline(y=50, line_dash="dash", line_color="red", annotation_text="50% Threshold")
            fig1.update_layout(
                title="Impact of Applicant Income",
                xaxis_title="Applicant Income (₹)",
                yaxis_title="Approval Probability (%)",
                height=400
            )
            st.plotly_chart(fig1, use_container_width=True)
        
        with col2:
            fig2 = go.Figure()
            fig2.add_trace(go.Scatter(
                x=loan_values,
                y=loan_probs,
                mode='lines+markers',
                name='Approval Probability',
                line=dict(color='#f45c43', width=3),
                marker=dict(size=8)
            ))
            fig2.add_hline(y=50, line_dash="dash", line_color="red", annotation_text="50% Threshold")
            fig2.update_layout(
                title="Impact of Loan Amount",
                xaxis_title="Loan Amount (₹)",
                yaxis_title="Approval Probability (%)",
                height=400
            )
            st.plotly_chart(fig2, use_container_width=True)
        
        # Insights
        st.subheader("💡 Key Insights")
        insights = []
        
        if income_probs[-1] > income_probs[0]:
            insights.append(f"✅ Increasing income from ₹{income_range[0]:,.0f} to ₹{income_range[1]:,.0f} increases approval probability by {income_probs[-1] - income_probs[0]:.1f}%")
        else:
            insights.append(f"⚠️ Income increase shows minimal impact on approval probability")
        
        if loan_probs[-1] < loan_probs[0]:
            insights.append(f"⚠️ Increasing loan amount from ₹{loan_amount_range[0]:,.0f} to ₹{loan_amount_range[1]:,.0f} decreases approval probability by {loan_probs[0] - loan_probs[-1]:.1f}%")
        else:
            insights.append(f"✅ Loan amount increase has minimal negative impact")
        
        for insight in insights:
            st.info(insight)

def prediction_history_page():
    st.header("📈 Prediction History")
    
    if not st.session_state.predictions_history:
        st.info("No predictions made yet. Make a prediction on the Single Prediction page to see history here.")
    else:
        # Convert to DataFrame
        history_df = pd.DataFrame(st.session_state.predictions_history)
        
        # Display statistics
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Total Predictions", len(history_df))
        with col2:
            approved_count = sum(history_df['prediction'] == 'Approved')
            st.metric("Approved", approved_count)
        with col3:
            rejected_count = sum(history_df['prediction'] == 'Rejected')
            st.metric("Rejected", rejected_count)
        with col4:
            avg_confidence = history_df['probability'].mean()
            st.metric("Avg Confidence", f"{avg_confidence:.1f}%")
        
        # Timeline visualization
        if len(history_df) > 1:
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=history_df['timestamp'],
                y=history_df['probability'],
                mode='lines+markers',
                name='Confidence',
                line=dict(color='#667eea', width=2),
                marker=dict(size=8)
            ))
            fig.update_layout(
                title="Prediction Confidence Over Time",
                xaxis_title="Timestamp",
                yaxis_title="Confidence (%)",
                height=400
            )
            st.plotly_chart(fig, use_container_width=True)
        
        # Detailed history table
        st.subheader("Detailed History")
        display_df = history_df[['timestamp', 'prediction', 'probability']].copy()
        st.dataframe(display_df, use_container_width=True)
        
        # Clear history button
        if st.button("🗑️ Clear History"):
            st.session_state.predictions_history = []
            st.success("History cleared!")
            st.rerun()

def model_info_page():
    st.header("📋 Model Information")
    
    st.subheader("Model Details")
    st.info("""
    **Model Type:** Support Vector Machine (SVM) with Linear Kernel
    
    **Training Accuracy:** ~79.86%
    
    **Test Accuracy:** ~83.33%
    
    **Features Used:**
    - Gender (Male/Female)
    - Marital Status (Yes/No)
    - Number of Dependents (0, 1, 2, 3+)
    - Education (Graduate/Not Graduate)
    - Self Employed (Yes/No)
    - Applicant Income (₹)
    - Coapplicant Income (₹)
    - Loan Amount (₹)
    - Loan Amount Term (months)
    - Credit History (Yes/No)
    - Property Area (Rural/Semiurban/Urban)
    """)
    
    st.subheader("Feature Importance")
    st.markdown("""
    While SVM models don't provide direct feature importance, based on the model's behavior:
    
    1. **Credit History** - Most critical factor
    2. **Loan Amount** - Significant impact on approval
    3. **Applicant Income** - Important for financial assessment
    4. **Loan-to-Income Ratio** - Key risk indicator
    5. **Property Area** - Location-based risk factor
    6. **Education** - Educational background consideration
    7. **Marital Status & Dependents** - Family situation impact
    """)
    
    st.subheader("How to Use")
    st.markdown("""
    1. **Single Prediction:** Fill out the loan application form and get instant predictions
    2. **Batch Prediction:** Upload a CSV file with multiple applications for bulk processing
    3. **What-If Analysis:** Explore how changing parameters affects approval probability
    4. **Prediction History:** Review all your previous predictions and track trends
    """)
    
    st.subheader("Tips for Better Approval")
    st.success("""
    ✅ Maintain a good credit history
    ✅ Keep debt-to-income ratio below 40%
    ✅ Apply for reasonable loan amounts relative to income
    ✅ Provide accurate and complete information
    ✅ Consider co-applicant income if available
    """)

if __name__ == "__main__":
    main()
