import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path
from sklearn.metrics import (
    confusion_matrix,
    ConfusionMatrixDisplay
)


st.set_page_config(
    page_title="MindScope | Mental Health Analytics",
    page_icon="",
    layout="wide",
    initial_sidebar_state="expanded"
)



BASE_DIR = Path(__file__).parent

DATA_PATH = (
    BASE_DIR / "Datasets" / "mental_health_risk_dataset.csv"
)

MODEL_PATH = (
    BASE_DIR / "models" / "mental_health_risk_xgboost.pkl"
)



@st.cache_data
def load_dataset():
    return pd.read_csv(DATA_PATH)


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


try:
    df = load_dataset()
    model = load_model()

except FileNotFoundError as error:
    st.error(f"Required file not found: {error}")
    st.stop()

except Exception as error:
    st.error(f"Something went wrong while loading files: {error}")
    st.stop()


TARGET = "mental_health_risk"

RISK_LABELS = {
    0: "Low Risk",
    1: "Moderate Risk",
    2: "High Risk"
}

RISK_COLORS = {
    "Low Risk": "#2E8B57",
    "Moderate Risk": "#E5A000",
    "High Risk": "#D9534F"
}

EDUCATION_MAPPING = {
    "High School": 0,
    "Bachelor": 1,
    "Master": 2,
    "PhD": 3
}

FEATURE_COLUMNS = [
    'gender_Male',
    'gender_Other',
    'marital_status_Married',
    'marital_status_Single',
    'employment_status_Self-Employed',
    'employment_status_Student',
    'employment_status_Unemployed',
    'age',
    'sleep_hours',
    'physical_activity_hours_per_week',
    'screen_time_hours_per_day',
    'work_stress_level',
    'academic_pressure_level',
    'job_satisfaction_score',
    'financial_stress_level',
    'social_support_score',
    'anxiety_score',
    'depression_score',
    'concentration_difficulty_level',
    'mood_swings_frequency',
    'working_hours_per_week',
    'stress_level',
    'education_level',
    'panic_attack_history',
    'family_history_mental_illness',
    'previous_mental_health_diagnosis',
    'therapy_history',
    'substance_use'
]

CATEGORICAL_COLUMNS = [
    'gender',
    'marital_status',
    'employment_status'
]

BINARY_COLUMNS = [
    'panic_attack_history',
    'family_history_mental_illness',
    'previous_mental_health_diagnosis',
    'therapy_history',
    'substance_use'
]

CONTINUOUS_COLUMNS = [
    'age',
    'sleep_hours',
    'physical_activity_hours_per_week',
    'screen_time_hours_per_day',
    'work_stress_level',
    'academic_pressure_level',
    'job_satisfaction_score',
    'financial_stress_level',
    'social_support_score',
    'anxiety_score',
    'depression_score',
    'concentration_difficulty_level',
    'mood_swings_frequency',
    'working_hours_per_week',
    'stress_level'
]

if hasattr(model, "feature_names_in_"):
    MODEL_FEATURES = list(model.feature_names_in_)
else:
    MODEL_FEATURES = FEATURE_COLUMNS

if set(MODEL_FEATURES) != set(FEATURE_COLUMNS):
    st.error(
        "The expected input features do not match the trained model. "
        "Please verify the preprocessing and model feature names."
    )
    st.stop()

if TARGET not in df.columns:
    st.error(f"Target column '{TARGET}' is missing from the dataset.")
    st.stop()


with st.sidebar:

    st.title("MindScope")

    st.caption("Mental Health Risk Analytics")

    st.divider()

    page = st.radio(
        "NAVIGATION",
        [
            "Risk Prediction",
            "Home",
            "EDA Dashboard",
            "Model Performance",
            "About Project"
        ]
    )

    st.divider()

    st.caption("Machine Learning Project")
    st.caption("Powered by XGBoost")


if page == "Home":

    st.title("MindScope")

    st.subheader(
        "Understanding Mental Health Through Data and Machine Learning"
    )

    st.write(
        """
        MindScope is an exploratory data analysis and machine learning
        project designed to study patterns associated with mental-health
        risk categories.

        Explore the dataset, investigate important features, compare
        machine learning algorithms and experiment with the trained
        XGBoost classification model.
        """
    )

    st.divider()

    st.header("Project Overview")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric(
            "Total Records",
            f"{df.shape[0]:,}"
        )

    with col2:
        st.metric(
            "Original Features",
            df.shape[1] - 1
        )

    with col3:
        st.metric(
            "Risk Categories",
            df[TARGET].nunique()
        )

    with col4:
        st.metric(
            "Selected Model",
            "XGBoost"
        )

    st.divider()

    st.header("Explore MindScope")

    col1, col2 = st.columns(2)

    with col1:

        with st.container(border=True):

            st.subheader("Exploratory Data Analysis")

            st.write(
                """
                Explore dataset distributions, statistical summaries,
                feature relationships and important patterns.
                """
            )

        with st.container(border=True):

            st.subheader("Model Performance")

            st.write(
                """
                Compare nine model configurations using accuracy,
                precision, recall, F1-score and cross-validation.
                """
            )

    with col2:

        with st.container(border=True):

            st.subheader("Risk Prediction")

            st.write(
                """
                Enter sample information and explore the predictions
                generated by the trained XGBoost model.
                """
            )

        with st.container(border=True):

            st.subheader("Feature Insights")

            st.write(
                """
                Understand which features contribute most to
                the model's predictions.
                """
            )

    st.divider()

    st.warning(
        """
        **Important Disclaimer**

        This application is an educational machine learning project.
        Its predictions represent experimental dataset classifications,
        not medical diagnoses, clinical assessments or treatment advice.
        """
    )


elif page == "EDA Dashboard":

    st.title("Exploratory Data Analysis")

    st.write(
        "Explore the dataset through interactive statistics and visualizations."
    )

    st.divider()

    st.header("Dataset Overview")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("Total Records", f"{len(df):,}")

    with col2:
        st.metric("Total Columns", df.shape[1])

    with col3:
        st.metric(
            "Missing Values",
            int(df.isnull().sum().sum())
        )

    with col4:
        st.metric(
            "Duplicate Records",
            int(df.duplicated().sum())
        )


    with st.expander("View Dataset Preview"):

        st.dataframe(
            df.head(20),
            use_container_width=True
        )

    with st.expander("View Statistical Summary"):

        st.dataframe(
            df.describe().T,
            use_container_width=True
        )

    st.divider()

    st.header("Target Variable Distribution")

    risk_counts = df[TARGET].value_counts().sort_index()

    risk_distribution = pd.DataFrame({
        "Risk Category": [
            RISK_LABELS.get(int(index), str(index))
            for index in risk_counts.index
        ],
        "Count": risk_counts.values
    })

    col1, col2 = st.columns(2)

    with col1:

        fig, ax = plt.subplots(figsize=(8, 5))

        ax.bar(
            risk_distribution["Risk Category"],
            risk_distribution["Count"]
        )

        ax.set_title("Mental Health Risk Distribution")
        ax.set_xlabel("Risk Category")
        ax.set_ylabel("Number of Records")

        plt.xticks(rotation=15)
        plt.tight_layout()

        st.pyplot(fig)
        plt.close(fig)

    with col2:

        fig, ax = plt.subplots(figsize=(7, 5))

        ax.pie(
            risk_distribution["Count"],
            labels=risk_distribution["Risk Category"],
            autopct="%1.1f%%",
            startangle=90
        )

        ax.set_title("Risk Category Percentage")

        st.pyplot(fig)
        plt.close(fig)

    st.dataframe(
        risk_distribution,
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    tab1, tab2, tab3, tab4 = st.tabs([
        "Demographics",
        "Mental Health",
        "Lifestyle",
        "Correlation Analysis"
    ])


    with tab1:

        st.subheader("Demographic Analysis")

        col1, col2 = st.columns(2)

        with col1:

            if "gender" in df.columns:

                gender_counts = df["gender"].value_counts()

                fig, ax = plt.subplots(figsize=(7, 5))

                ax.bar(
                    gender_counts.index,
                    gender_counts.values
                )

                ax.set_title("Gender Distribution")
                ax.set_ylabel("Count")

                st.pyplot(fig)
                plt.close(fig)

        with col2:

            if "employment_status" in df.columns:

                employment_counts = (
                    df["employment_status"].value_counts()
                )

                fig, ax = plt.subplots(figsize=(7, 5))

                ax.bar(
                    employment_counts.index,
                    employment_counts.values
                )

                ax.set_title("Employment Status Distribution")
                ax.set_ylabel("Count")

                plt.xticks(rotation=20)

                st.pyplot(fig)
                plt.close(fig)

        if "age" in df.columns:

            st.subheader("Age Distribution")

            fig, ax = plt.subplots(figsize=(10, 5))

            sns.histplot(
                df["age"],
                bins=30,
                kde=True,
                ax=ax
            )

            ax.set_title("Age Distribution")
            ax.set_xlabel("Age")

            st.pyplot(fig)
            plt.close(fig)

    with tab2:

        st.subheader("Mental Health Indicators")

        mental_features = [
            "anxiety_score",
            "depression_score",
            "panic_attack_history",
            "concentration_difficulty_level",
            "mood_swings_frequency"
        ]

        available_features = [
            col for col in mental_features if col in df.columns
        ]

        selected_feature = st.selectbox(
            "Select a mental health feature",
            available_features
        )

        fig, ax = plt.subplots(figsize=(10, 5))

        sns.boxplot(
            data=df,
            x=TARGET,
            y=selected_feature,
            ax=ax
        )

        ax.set_title(
            f"{selected_feature.replace('_', ' ').title()} by Risk Category"
        )

        ax.set_xlabel("Mental Health Risk")
        ax.set_ylabel(selected_feature.replace("_", " ").title())

        st.pyplot(fig)
        plt.close(fig)

        col1, col2 = st.columns(2)

        with col1:

            if "anxiety_score" in df.columns:

                st.subheader("Anxiety Score")

                anxiety_avg = df.groupby(TARGET)[
                    "anxiety_score"
                ].mean()

                st.bar_chart(anxiety_avg)

        with col2:

            if "depression_score" in df.columns:

                st.subheader("Depression Score")

                depression_avg = df.groupby(TARGET)[
                    "depression_score"
                ].mean()

                st.bar_chart(depression_avg)


    with tab3:

        st.subheader("Lifestyle Analysis")

        lifestyle_features = [
            "sleep_hours",
            "physical_activity_hours_per_week",
            "screen_time_hours_per_day",
            "work_stress_level",
            "financial_stress_level",
            "social_support_score"
        ]

        available_lifestyle = [
            col for col in lifestyle_features if col in df.columns
        ]

        selected_lifestyle = st.selectbox(
            "Select a lifestyle feature",
            available_lifestyle
        )

        fig, ax = plt.subplots(figsize=(10, 5))

        sns.boxplot(
            data=df,
            x=TARGET,
            y=selected_lifestyle,
            ax=ax
        )

        ax.set_title(
            f"{selected_lifestyle.replace('_', ' ').title()} by Risk Category"
        )

        st.pyplot(fig)
        plt.close(fig)

        if "sleep_hours" in df.columns:

            st.subheader("Average Sleep Hours by Risk Category")

            sleep_avg = df.groupby(TARGET)[
                "sleep_hours"
            ].mean()

            st.bar_chart(sleep_avg)


    with tab4:

        st.subheader("Correlation Heatmap")

        numeric_df = df.select_dtypes(include=np.number)

        correlation = numeric_df.corr()

        fig, ax = plt.subplots(figsize=(14, 10))

        sns.heatmap(
            correlation,
            cmap="coolwarm",
            center=0,
            annot=False,
            ax=ax
        )

        ax.set_title("Feature Correlation Heatmap")

        st.pyplot(fig)
        plt.close(fig)

        if TARGET in correlation.columns:

            st.subheader("Features Correlated with Target")

            target_corr = (
                correlation[TARGET]
                .drop(TARGET)
                .sort_values(key=abs, ascending=False)
            )

            st.dataframe(
                target_corr.rename("Correlation"),
                use_container_width=True
            )

    st.divider()

    st.header("Key EDA Insights")

    st.info(
        """
        **Important observations from the analysis:**

        - Anxiety and depression scores showed positive associations
          with mental-health risk.
        - Panic attack history showed one of the strongest positive
          correlations with the target.
        - Sleep hours showed a negative association with the target.
        - Social support showed a negative association with risk.
        - Age and screen time showed very weak linear correlations
          with the target.
        
        These are dataset-level associations and should not be
        interpreted as causal or clinical relationships.
        """
    )

elif page == "Model Performance":

    st.title("Model Performance Dashboard")

    st.write(
        "Comprehensive comparison of all machine learning "
        "models and configurations evaluated in this project."
    )

    st.divider()


    st.header("1. Overall Model Comparison")

    model_results = pd.DataFrame({

        "Model": [
            "XGBoost",
            "Random Forest",
            "ANN - SGD Momentum",
            "ANN - SGD",
            "Logistic Regression",
            "ANN - Reduced Adagrad",
            "ANN - Adagrad",
            "Gaussian Naive Bayes",
            "Perceptron"
        ],

        "Accuracy": [
            0.9984, 0.9730, 0.9522,
            0.8776, 0.7490, 0.7304,
            0.7232, 0.7470, 0.6274
        ],

        "Macro Precision": [
            0.9988, 0.9803, 0.9567,
            0.8781, 0.7578, 0.7322,
            0.7275, 0.8122, 0.6260
        ],

        "Macro Recall": [
            0.9968, 0.9472, 0.9324,
            0.8608, 0.7231, 0.6894,
            0.6816, 0.6445, 0.5876
        ],

        "Macro F1": [
            0.9978, 0.9617, 0.9434,
            0.8686, 0.7377, 0.7060,
            0.6991, 0.6722, 0.6020
        ],

        "Weighted F1": [
            0.9984, 0.9724, 0.9519,
            0.8771, 0.7485, 0.7284,
            0.7213, 0.7315, 0.6251
        ]

    })

    model_results = model_results.sort_values(
        "Macro F1",
        ascending=False
    ).reset_index(drop=True)

    model_results.insert(
        0,
        "Rank",
        range(1, len(model_results) + 1)
    )

    st.dataframe(
        model_results.style.format({
            "Accuracy": "{:.2%}",
            "Macro Precision": "{:.2%}",
            "Macro Recall": "{:.2%}",
            "Macro F1": "{:.2%}",
            "Weighted F1": "{:.2%}"
        }),
        use_container_width=True,
        hide_index=True
    )

    st.caption(
        "All metrics are calculated on the held-out test dataset."
    )

    st.divider()


    st.header("2. Model Configuration Details")

    configuration_data = [

        {
            "Model": "Logistic Regression",
            "Algorithm": "Linear Classification",
            "Configuration": "max_iter=1000, random_state=42",
            "Features": 28,
            "Optimizer": "LBFGS"
        },

        {
            "Model": "Gaussian Naive Bayes",
            "Algorithm": "Probabilistic Classification",
            "Configuration": "Default GaussianNB",
            "Features": 28,
            "Optimizer": "Not Applicable"
        },

        {
            "Model": "Random Forest",
            "Algorithm": "Ensemble - Bagging",
            "Configuration": "n_estimators=200, random_state=42",
            "Features": 28,
            "Optimizer": "Not Applicable"
        },

        {
            "Model": "XGBoost",
            "Algorithm": "Ensemble - Gradient Boosting",
            "Configuration": "n_estimators=200, learning_rate=0.1, max_depth=6",
            "Features": 28,
            "Optimizer": "Gradient Boosting"
        },

        {
            "Model": "Perceptron",
            "Algorithm": "Linear Neural Classifier",
            "Configuration": "max_iter=1000, tol=0.001",
            "Features": 28,
            "Optimizer": "Perceptron Learning Rule"
        },

        {
            "Model": "ANN - Adagrad",
            "Algorithm": "Artificial Neural Network",
            "Configuration": "Dense(64) → Dense(32) → Dense(3), Dropout=0.2",
            "Features": 28,
            "Optimizer": "Adagrad"
        },

        {
            "Model": "ANN - Reduced Adagrad",
            "Algorithm": "Artificial Neural Network",
            "Configuration": "Dense(64) → Dense(32) → Dense(3), Dropout=0.2",
            "Features": 20,
            "Optimizer": "Adagrad"
        },

        {
            "Model": "ANN - SGD",
            "Algorithm": "Artificial Neural Network",
            "Configuration": "Dense(64) → Dense(32) → Dense(3), Dropout=0.2",
            "Features": 20,
            "Optimizer": "SGD, learning_rate=0.01"
        },

        {
            "Model": "ANN - SGD Momentum",
            "Algorithm": "Artificial Neural Network",
            "Configuration": "Dense(64) → Dense(32) → Dense(3), Dropout=0.2",
            "Features": 20,
            "Optimizer": "SGD, learning_rate=0.01, momentum=0.9"
        }

    ]

    configuration_df = pd.DataFrame(configuration_data)

    st.dataframe(
        configuration_df,
        use_container_width=True,
        hide_index=True
    )

    st.divider()


    st.header("3. Five-Fold Cross-Validation Results")

    cv_results = pd.DataFrame({

        "Model": [
            "XGBoost",
            "Random Forest",
            "ANN - SGD Momentum"
        ],

        "Mean CV Accuracy": [
            0.9978,
            0.9703,
            0.9378
        ],

        "Accuracy Std Dev": [
            0.0007314,
            np.nan,
            0.0094808
        ],

        "Mean CV Macro F1": [
            0.9969429,
            0.9576974,
            0.9292462
        ],

        "Macro F1 Std Dev": [
            np.nan,
            np.nan,
            0.0123315
        ]

    })

    st.dataframe(
        cv_results.style.format({
            "Mean CV Accuracy": "{:.2%}",
            "Accuracy Std Dev": "{:.4f}",
            "Mean CV Macro F1": "{:.2%}",
            "Macro F1 Std Dev": "{:.4f}"
        }),
        use_container_width=True,
        hide_index=True
    )

    st.caption(
        "Standard deviations are displayed only where they were calculated. "
        "Cross-validation was not performed for every model."
    )

    st.divider()


    st.header("4. Model Accuracy Comparison")

    fig, ax = plt.subplots(figsize=(11, 6))

    sorted_results = model_results.sort_values(
        "Accuracy",
        ascending=True
    )

    ax.barh(
        sorted_results["Model"],
        sorted_results["Accuracy"]
    )

    ax.set_xlabel("Test Accuracy")
    ax.set_title("Accuracy Comparison of All Models")
    ax.set_xlim(0, 1)

    st.pyplot(fig)
    plt.close(fig)

    st.divider()


    st.header("5. Detailed Metric Comparison")

    selected_metric = st.selectbox(
        "Select Evaluation Metric",
        [
            "Accuracy",
            "Macro Precision",
            "Macro Recall",
            "Macro F1",
            "Weighted F1"
        ]
    )

    metric_chart = model_results.sort_values(
        selected_metric,
        ascending=True
    )

    fig, ax = plt.subplots(figsize=(11, 6))

    ax.barh(
        metric_chart["Model"],
        metric_chart[selected_metric]
    )

    ax.set_xlabel(selected_metric)
    ax.set_title(f"{selected_metric} Comparison")
    ax.set_xlim(0, 1)

    st.pyplot(fig)
    plt.close(fig)

    st.divider()


    st.header("6. Selected Model: XGBoost")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Test Accuracy", "99.84%")

    with col2:
        st.metric("Test Macro F1", "99.78%")

    with col3:
        st.metric("CV Accuracy", "99.78%")

    st.success(
        "XGBoost was selected as the final model based on its "
        "test and cross-validation performance."
    )

    st.divider()

    st.header("7. XGBoost Feature Importance")

    importance_df = pd.DataFrame({

        "Feature": MODEL_FEATURES,

        "Importance": model.feature_importances_

    }).sort_values(
        "Importance",
        ascending=False
    )

    top_n = st.slider(
        "Number of features to display",
        min_value=5,
        max_value=len(importance_df),
        value=15
    )

    top_features = importance_df.head(top_n).sort_values(
        "Importance",
        ascending=True
    )

    fig, ax = plt.subplots(figsize=(11, 7))

    ax.barh(
        top_features["Feature"],
        top_features["Importance"]
    )

    ax.set_title("XGBoost Feature Importance")
    ax.set_xlabel("Importance Score")

    st.pyplot(fig)
    plt.close(fig)

    with st.expander("View Complete Feature Importance Table"):

        st.dataframe(
            importance_df,
            use_container_width=True,
            hide_index=True
        )

    st.warning(
        """
        These results reflect performance on this particular dataset.
        Exceptionally high scores may be influenced by the dataset's
        generation and target-construction process. External validation
        is necessary before considering real-world applications.
        """
    )


elif page == "Risk Prediction":

    st.title("Mental Health Risk Prediction")

    st.warning(
        "This is an experimental model demonstration, not a medical diagnosis."
    )

    st.divider()

    st.header("Enter Information")

    with st.form("prediction_form"):


        st.subheader("1. Demographic Information")

        col1, col2 = st.columns(2)

        with col1:

            gender = st.selectbox(
                "Gender",
                ["Female", "Male", "Other"]
            )

            marital_status = st.selectbox(
                "Marital Status",
                ["Divorced", "Married", "Single"]
            )

        with col2:

            education_level = st.selectbox(
                "Education Level",
                ["High School", "Bachelor", "Master", "PhD"]
            )

            employment_status = st.selectbox(
                "Employment Status",
                [
                    "Employed",
                    "Self-Employed",
                    "Unemployed",
                    "Student"
                ]
            )


        st.divider()

        st.subheader("2. Lifestyle and Personal Information")

        numeric_values = {}

        numeric_groups = {

            "Personal Information": [
                "age",
                "sleep_hours",
                "physical_activity_hours_per_week",
                "screen_time_hours_per_day"
            ],

            "Stress and Lifestyle": [
                "work_stress_level",
                "academic_pressure_level",
                "job_satisfaction_score",
                "financial_stress_level",
                "social_support_score",
                "working_hours_per_week",
                "stress_level"
            ],

            "Mental Health Indicators": [
                "anxiety_score",
                "depression_score",
                "concentration_difficulty_level",
                "mood_swings_frequency"
            ]

        }

        for group_name, features in numeric_groups.items():

            st.markdown(f"**{group_name}**")

            columns = st.columns(2)

            for index, feature in enumerate(features):

                if feature not in df.columns:
                    st.error(
                        f"Dataset feature '{feature}' was not found."
                    )
                    st.stop()

                min_value = float(df[feature].min())
                max_value = float(df[feature].max())
                default_value = float(df[feature].median())

                # Use integer input for integer-valued features.
                is_integer = (
                    pd.api.types.is_integer_dtype(df[feature])
                )

                if is_integer:

                    min_value = int(min_value)
                    max_value = int(max_value)
                    default_value = int(round(default_value))

                    step = 1

                else:

                    step = 0.1

                with columns[index % 2]:

                    numeric_values[feature] = st.number_input(
                        feature.replace("_", " ").title(),
                        min_value=min_value,
                        max_value=max_value,
                        value=default_value,
                        step=step
                    )


        st.divider()

        st.subheader("3. Personal and Family History")

        binary_values = {}

        binary_labels = {

            "panic_attack_history": "History of Panic Attacks",

            "family_history_mental_illness":
                "Family History of Mental Illness",

            "previous_mental_health_diagnosis":
                "Previous Mental Health Diagnosis",

            "therapy_history":
                "Previous Therapy History",

            "substance_use":
                "Substance Use"

        }

        col1, col2 = st.columns(2)

        for index, feature in enumerate(BINARY_COLUMNS):

            with (col1 if index % 2 == 0 else col2):

                answer = st.selectbox(
                    binary_labels[feature],
                    ["No", "Yes"],
                    key=feature
                )

                binary_values[feature] = (
                    1 if answer == "Yes" else 0
                )

        st.divider()

        submitted = st.form_submit_button(
            "Predict Mental Health Risk",
            use_container_width=True
        )


    if submitted:

        input_data = {

            "gender_Male": int(gender == "Male"),

            "gender_Other": int(gender == "Other"),

            "marital_status_Married":
                int(marital_status == "Married"),

            "marital_status_Single":
                int(marital_status == "Single"),

            "employment_status_Self-Employed":
                int(employment_status == "Self-Employed"),

            "employment_status_Student":
                int(employment_status == "Student"),

            "employment_status_Unemployed":
                int(employment_status == "Unemployed"),

            "education_level":
                EDUCATION_MAPPING[education_level]

        }

        input_data.update(numeric_values)
        input_data.update(binary_values)

        input_df = pd.DataFrame(
            [input_data],
            columns=MODEL_FEATURES
        )

        try:

            prediction = int(model.predict(input_df)[0])

            predicted_label = RISK_LABELS.get(
                prediction,
                f"Class {prediction}"
            )

            st.divider()

            st.header("Prediction Result")

            if prediction == 0:

                st.success(
                    f"Predicted Category: {predicted_label}"
                )

            elif prediction == 1:

                st.warning(
                    f"Predicted Category: {predicted_label}"
                )

            else:

                st.error(
                    f"Predicted Category: {predicted_label}"
                )

            # Prediction probabilities

            if hasattr(model, "predict_proba"):

                probabilities = model.predict_proba(input_df)[0]

                st.subheader("Model Prediction Probabilities")

                probability_df = pd.DataFrame({

                    "Risk Category": [
                        RISK_LABELS.get(i, f"Class {i}")
                        for i in range(len(probabilities))
                    ],

                    "Probability": probabilities

                })

                st.dataframe(
                    probability_df.style.format({
                        "Probability": "{:.2%}"
                    }),
                    use_container_width=True,
                    hide_index=True
                )

                st.bar_chart(
                    probability_df.set_index("Risk Category")
                )

            st.info(
                """
                **Interpretation:** This result is generated by a
                machine learning model trained on a particular dataset.
                It should not be used to assess an individual's actual
                mental-health condition.
                """
            )

        except Exception as error:

            st.error(
                f"Prediction could not be generated: {error}"
            )



elif page == "About Project":

    st.title("ℹAbout MindScope")

    st.subheader("Project Overview")

    st.write(
        """
        MindScope is a machine learning project focused on
        exploratory data analysis and multiclass classification
        of mental-health risk categories.
        """
    )

    st.divider()

    st.header("Project Dataset")

    col1, col2 = st.columns(2)

    with col1:

        st.metric(
            "Dataset Size",
            f"{df.shape[0]:,} Records"
        )

        st.metric(
            "Original Features",
            df.shape[1] - 1
        )

    with col2:

        st.metric(
            "Target Variable",
            TARGET
        )

        st.metric(
            "Classification Classes",
            df[TARGET].nunique()
        )

    st.divider()

    st.header("Machine Learning Workflow")

    st.write(
        """
        1. Dataset collection and understanding.
        2. Exploratory Data Analysis.
        3. Data cleaning and preprocessing.
        4. Categorical feature encoding.
        5. Train-test splitting.
        6. Feature scaling where required.
        7. Training and comparison of machine learning models.
        8. Five-fold Stratified Cross-Validation.
        9. Final XGBoost model selection.
        10. Model serialization using Joblib.
        11. Streamlit application development.
        """
    )

    st.divider()

    st.header("Technologies Used")

    col1, col2, col3 = st.columns(3)

    with col1:

        st.markdown("**Programming**")

        st.write("Python")
        st.write("Jupyter Notebook")

    with col2:

        st.markdown("**Data Analysis**")

        st.write("Pandas")
        st.write("NumPy")
        st.write("Matplotlib")
        st.write("Seaborn")

    with col3:

        st.markdown("**Machine Learning**")

        st.write("Scikit-learn")
        st.write("XGBoost")
        st.write("TensorFlow / Keras")
        st.write("Streamlit")

    st.divider()

    st.header("Final Model Results")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Test Accuracy", "99.84%")

    with col2:
        st.metric("Macro F1-score", "99.78%")

    with col3:
        st.metric("CV Accuracy", "99.78%")

    st.divider()

    st.header("Project Limitations")

    st.write(
        """
        - Model performance is specific to the dataset used.
        - High evaluation scores do not establish real-world reliability.
        - Dataset generation and target construction may influence results.
        - Predictions are not clinical assessments.
        - External validation would be necessary before any real-world use.
        """
    )

    st.warning(
        "MindScope is an educational data science project, "
        "not a healthcare or diagnostic application."
    )

    st.divider()