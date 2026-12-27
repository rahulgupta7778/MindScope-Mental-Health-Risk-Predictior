# MindScope – Mental Health Risk Analysis & Prediction

MindScope is a machine learning-based application that explores mental health risk factors and predicts potential mental health risk categories using personal, lifestyle, and psychological indicators.

The project combines Exploratory Data Analysis (EDA), machine learning model comparison, feature importance analysis, and an interactive Streamlit application.

**Live Application : ** https://mindscope-mental-risk.streamlit.app

> **Disclaimer:** MindScope is an educational and experimental machine learning project. Its predictions are not medical diagnoses, clinical assessments, or substitutes for professional mental health support.

## Features

- Interactive mental health dataset exploration.
- Exploratory Data Analysis with visualizations and statistical insights.
- Comparison of nine machine learning models.
- Model evaluation using accuracy, precision, recall, and F1-score.
- Cross-validation analysis.
- Feature importance visualization.
- Mental health risk prediction using the trained XGBoost model.
- Interactive Streamlit dashboard.

## Dataset

- **Records:** 25,000
- **Original columns:** 25
- **Target variable:** `mental_health_risk`
- **Prediction classes:**
  - 0 – Low Risk
  - 1 – Moderate Risk
  - 2 – High Risk

The dataset was downloaded from Hugging Face. A likely matching repository is:

`jason1966/algozee_mental-health-disorder-risk-assessment-dataset`

The exact dataset provenance and redistribution license should be verified before redistributing the dataset.

## Machine Learning Models

Nine machine learning models were trained and evaluated.

| Model | Accuracy | Macro F1 | Weighted F1 |
|---|---:|---:|---:|
| XGBoost | 99.84% | 99.78% | 99.84% |
| Random Forest | 97.30% | 96.17% | 97.24% |
| ANN – SGD Momentum | 95.22% | 94.34% | 95.19% |
| ANN – SGD | 87.76% | 86.86% | 87.71% |
| Logistic Regression | 74.90% | 73.77% | 74.85% |
| ANN – Reduced Adagrad | 73.04% | 70.60% | 72.84% |
| ANN – Adagrad | 72.32% | 69.91% | 72.13% |
| Gaussian Naive Bayes | 74.70% | 67.22% | 73.15% |
| Perceptron | 62.74% | 60.20% | 62.51% |

### Final Model: XGBoost

The XGBoost classifier achieved the best test performance.

- Test Accuracy: **99.84%**
- Macro F1-score: **99.78%**
- Weighted F1-score: **99.84%**
- 5-Fold Cross-Validation Accuracy: **99.78%**
- 5-Fold Cross-Validation Macro F1-score: **99.69%**

**Important:** These results describe performance on this particular dataset and split. They do not establish clinical reliability or generalization to real-world populations. The unusually high scores warrant further investigation into possible target construction and data leakage.

## Key Feature Insights

The most influential features in the final XGBoost model included:

1. Depression Score
2. Anxiety Score
3. Panic Attack History
4. Sleep Hours
5. Work Stress Level
6. Financial Stress Level
7. Family History of Mental Illness
8. Social Support Score
9. Physical Activity Hours per Week

Feature importance indicates how the trained model uses these variables. It does not establish that they cause mental health conditions.

## Technology Stack

- **Programming Language:** Python
- **Data Analysis:** Pandas, NumPy
- **Visualization:** Matplotlib, Seaborn
- **Machine Learning:** Scikit-learn, XGBoost
- **Model Serialization:** Joblib
- **Application:** Streamlit
- **Development Environment:** Jupyter Notebook, VS Code

## Project Structure

```text
Mental Health/
│
├── Datasets/
│   └── mental_health_risk_dataset.csv
│
├── models/
│   └── mental_health_risk_xgboost.pkl
│
├── .streamlit/
│   └── config.toml
│
├── main.ipynb
├── app.py
├── requirements.txt
├── .python-version
├── .gitignore
├── LICENSE
└── README.md
```

### Main Files

- **main.ipynb:** Jupyter Notebook containing data exploration, preprocessing, model training, and evaluation.
- **app.py:** Streamlit application for interactive data exploration and mental health risk prediction.
- **models/:** Contains the saved trained XGBoost model.
- **Datasets/:** Contains the dataset used for analysis and model development.
- **requirements.txt:** Lists the Python dependencies required to run the project.
- **.python-version:** Specifies the Python version for the project environment.
- **.streamlit/config.toml:** Contains Streamlit application configuration.

## Installation and Usage

### 1. Clone the Repository

```bash
git clone https://github.com/rahulgupta7778/MindScope-Mental-Health-Risk-Predictior.git
```

### 2. Navigate to the Project Directory

```bash
cd Mental-Health
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Streamlit Application

```bash
streamlit run app.py
```

The application will open in your default browser.

## Limitations

- Predictions depend on the dataset used during training.
- The dataset's provenance and collection methodology require verification.
- High evaluation scores may reflect patterns specific to the dataset, including possible target leakage.
- The model has not been clinically validated.
- Feature importance does not imply causation.
- The application should not be used for diagnosis or treatment decisions.

## License

This project uses the MIT License for its original project code.

The dataset and third-party dependencies may have separate licensing conditions. Refer to their respective owners and licenses before redistribution.

## Author

Developed as a machine learning and data science project focused on mental health risk analysis and prediction.