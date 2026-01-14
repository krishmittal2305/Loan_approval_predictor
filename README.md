# 💰 Loan Approval Predictor

A production-ready, professional-grade Streamlit application for loan approval prediction using machine learning.

## 🚀 Features

### Core Functionality
- **Single Prediction**: Interactive form for individual loan applications
- **Batch Prediction**: Process multiple applications via CSV upload
- **What-If Analysis**: Explore how different parameters affect approval probability
- **Prediction History**: Track and analyze all predictions over time
- **Model Information**: Detailed insights about the model and features

### Innovative Features
- 📊 **Real-time Financial Metrics**: Debt-to-income ratio, loan-to-income ratio, EMI calculations
- 📈 **Interactive Visualizations**: Probability distributions, trend analysis, impact charts
- ⚠️ **Risk Assessment**: Automatic identification of risk factors
- 💡 **Smart Insights**: AI-powered recommendations and what-if scenarios
- 🎨 **Modern UI**: Professional gradient design with responsive layout
- 📥 **Export Functionality**: Download predictions as CSV

## 📋 Prerequisites

- Python 3.8 or higher
- `loan_model.pkl` file (trained model)
- Required Python packages (see requirements.txt)

## 🛠️ Installation

1. **Clone or download this repository**

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Ensure `loan_model.pkl` is in the same directory as `app.py`**

## 🎯 Usage

1. **Start the Streamlit app**:
   ```bash
   streamlit run app.py
   ```

2. **Access the application**:
   - The app will automatically open in your default web browser
   - Default URL: `http://localhost:8501`

3. **Navigate through the pages**:
   - **Single Prediction**: Fill out the form and get instant predictions
   - **Batch Prediction**: Upload CSV file for bulk processing
   - **What-If Analysis**: Experiment with different parameter values
   - **Prediction History**: View all your previous predictions
   - **Model Information**: Learn about the model and features

## 📊 Input Features

The model uses the following features:

| Feature | Description | Values |
|---------|-------------|--------|
| Gender | Applicant's gender | Male, Female |
| Married | Marital status | Yes, No |
| Dependents | Number of dependents | 0, 1, 2, 3+ |
| Education | Education level | Graduate, Not Graduate |
| Self_Employed | Self-employment status | Yes, No |
| ApplicantIncome | Monthly income (₹) | Numeric |
| CoapplicantIncome | Co-applicant income (₹) | Numeric |
| LoanAmount | Requested loan amount (₹) | Numeric |
| Loan_Amount_Term | Loan term in months | Numeric (typically 360) |
| Credit_History | Credit history status | Yes (1.0), No (0.0) |
| Property_Area | Property location | Rural, Semiurban, Urban |

## 📁 CSV Template for Batch Prediction

When uploading a CSV file for batch prediction, ensure it contains the following columns:

```csv
Gender,Married,Dependents,Education,Self_Employed,ApplicantIncome,CoapplicantIncome,LoanAmount,Loan_Amount_Term,Credit_History,Property_Area
Male,Yes,0,Graduate,No,5000,0.0,100,360,1.0,Urban
Female,No,1,Graduate,Yes,6000,2000.0,150,360,1.0,Rural
```

## 🎨 Features Overview

### Single Prediction Page
- Interactive form with all required fields
- Real-time financial metrics calculation
- Visual probability distribution
- Risk factor identification
- Instant prediction results

### Batch Prediction Page
- CSV file upload with validation
- Bulk processing of multiple applications
- Summary statistics and visualizations
- Downloadable results in CSV format

### What-If Analysis Page
- Interactive parameter exploration
- Impact visualization for income and loan amount
- Key insights and recommendations
- Trend analysis

### Prediction History Page
- Complete prediction log
- Confidence trend visualization
- Statistical summaries
- Export capabilities

## 🔧 Model Information

- **Algorithm**: Support Vector Machine (SVM) with Linear Kernel
- **Training Accuracy**: ~79.86%
- **Test Accuracy**: ~83.33%
- **Model File**: `loan_model.pkl`

## 📝 Notes

- The model expects encoded categorical features (as per training data)
- Credit History is the most critical factor for loan approval
- Financial ratios (DTI, LTI) are calculated automatically
- All predictions are saved in session state for history tracking

## 🐛 Troubleshooting

**Issue**: Model file not found
- **Solution**: Ensure `loan_model.pkl` is in the same directory as `app.py`

**Issue**: Import errors
- **Solution**: Install all requirements: `pip install -r requirements.txt`

**Issue**: Predictions not working
- **Solution**: Verify that input data matches the expected format and ranges

## 📄 License

This project is open source and available for use.

## 🤝 Contributing

Feel free to submit issues, fork the repository, and create pull requests for any improvements.

## 📧 Support

For questions or issues, please open an issue in the repository.

---

**Built with ❤️ using Streamlit**
