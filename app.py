
from pathlib import Path
from datetime import datetime, timezone
import os

import joblib
import pandas as pd
import streamlit as st

try:
    from pymongo import MongoClient
except ImportError:
    MongoClient = None


import os
from dotenv import load_dotenv
from pymongo import MongoClient

load_dotenv()

MONGODB_URI = os.getenv("MONGODB_URI")
MONGODB_DATABASE = os.getenv(
    "MONGODB_DATABASE",
    "employee_attrition_db"
)

# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent

MODEL_PATH = ROOT / "models" / "best_attrition_model.joblib"
DATA_PATH = ROOT / "outputs" / "employee_attrition_risk_dashboard.csv"
RAW_DATA_PATH = ROOT / "data" / "WA_Fn-UseC_-HR-Employee-Attrition.csv"

DROP_COLUMNS = [
    "EmployeeCount",
    "EmployeeNumber",
    "Over18",
    "StandardHours",
]

RISK_ORDER = ["Low", "Medium", "High", "Critical"]


@st.cache_resource
def get_mongo_client():
    if not MONGODB_URI:
        raise ValueError("MONGODB_URI is missing from the .env file")

    client = MongoClient(
        MONGODB_URI,
        serverSelectionTimeoutMS=10000
    )
    client.admin.command("ping")
    return client


def get_mongo_collection(collection_name):
    client = get_mongo_client()
    return client[MONGODB_DATABASE][collection_name]

# ============================================================
# 2. STREAMLIT PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Employee Attrition Risk Analytics",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.title("Employee Attrition Risk Scoring & Prioritisation")

st.caption(
    "Machine learning decision-support prototype for exploring "
    "employee attrition risk. Predictions are estimates, not facts."
)


# ============================================================
# 3. LOAD MODEL AND DATA
# ============================================================

@st.cache_resource
def load_model():
    """Load the saved machine learning pipeline."""
    if not MODEL_PATH.exists():
        return None

    return joblib.load(MODEL_PATH)


@st.cache_data
def load_dashboard():
    """Load the prepared employee risk dashboard dataset."""
    if not DATA_PATH.exists():
        return None

    return pd.read_csv(DATA_PATH)


@st.cache_data
def load_raw_data():
    """Load the original employee dataset used to build the form."""
    if not RAW_DATA_PATH.exists():
        return None

    return pd.read_csv(RAW_DATA_PATH)


# ============================================================
# 4. RISK CATEGORISATION
# ============================================================

def get_risk_category(score):
    """
    Categorise the estimated probability on a 0–100 scale.

    Thresholds are prototype defaults and should be validated
    before operational use.
    """
    if score < 25:
        return "Low"
    elif score < 50:
        return "Medium"
    elif score < 75:
        return "High"
    else:
        return "Critical"


# ============================================================
# 5. MONGODB FUNCTIONS
# ============================================================

def get_mongo_collection(collection_name):
    """Connect to MongoDB and return the requested collection."""
    if MongoClient is None:
        return None, "pymongo is not installed. Run: pip install pymongo"

    uri = os.getenv(
        "MONGODB_URI",
        "mongodb://localhost:27017",
    )

    try:
        client = MongoClient(
            uri,
            serverSelectionTimeoutMS=2000,
        )

        client.admin.command("ping")

        database_name = os.getenv(
            "MONGODB_DATABASE",
            "employee_attrition_db",
        )

        return client[database_name][collection_name], None

    except Exception as exc:
        return None, f"MongoDB is unavailable: {exc}"


def save_prediction(record):
    """Save a prediction record to MongoDB."""
    collection, error = get_mongo_collection("prediction_history")

    if collection is None:
        return False, error

    try:
        collection.insert_one(record)
        return True, None

    except Exception as exc:
        return False, f"Could not save prediction: {exc}"


def load_prediction_history(limit=100):
    """Retrieve recent predictions from MongoDB."""
    collection, error = get_mongo_collection("prediction_history")

    if collection is None:
        return None, error

    try:
        records = list(
            collection.find(
                {},
                {"_id": 0},
            )
            .sort("created_at", -1)
            .limit(limit)
        )

        return pd.DataFrame(records), None

    except Exception as exc:
        return None, f"Could not load prediction history: {exc}"


# ============================================================
# 6. INITIALISE APPLICATION RESOURCES
# ============================================================

df = load_dashboard()
raw_df = load_raw_data()

try:
    model = load_model()
    model_error = None
except Exception as exc:
    model = None
    model_error = str(exc)


# ============================================================
# 7. CHECK REQUIRED DASHBOARD DATA
# ============================================================

if df is None:
    st.error(
        "Dashboard dataset not found. Check that this file exists:\n\n"
        "outputs/employee_attrition_risk_dashboard.csv"
    )
    st.info(
        "If the file has not been generated, run "
        "`python src/train_pipeline.py` from the project folder."
    )
    st.stop()


required_dashboard_columns = [
    "Risk_Score",
    "Risk_Category",
    "Actual_Attrition",
]

missing_columns = [
    column
    for column in required_dashboard_columns
    if column not in df.columns
]

if missing_columns:
    st.error(
        "The dashboard dataset is missing required columns: "
        + ", ".join(missing_columns)
    )
    st.stop()


# ============================================================
# 8. SIDEBAR
# ============================================================

st.sidebar.title("📊 Attrition Analytics")

st.sidebar.caption(
    "Employee Attrition Risk Scoring & Prioritisation"
)

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "Individual Prediction",
        "Prediction History",
    ],
)

st.sidebar.divider()

st.sidebar.markdown("**Risk categories**")
st.sidebar.write("🟢 Low: below 25%")
st.sidebar.write("🟡 Medium: 25%–49.99%")
st.sidebar.write("🟠 High: 50%–74.99%")
st.sidebar.write("🔴 Critical: 75% or above")

st.sidebar.caption(
    "Risk thresholds are configurable prototype defaults."
)


# ============================================================
# 9. DASHBOARD PAGE
# ============================================================

if page == "Dashboard":

    st.header("Employee Attrition Overview")

    st.write(
        "Explore model-generated risk estimates, review the "
        "risk distribution, and download filtered results."
    )

    total_employees = len(df)

    high_critical_count = int(
        df["Risk_Category"].isin(["High", "Critical"]).sum()
    )

    critical_count = int(
        (df["Risk_Category"] == "Critical").sum()
    )

    actual_attrition_count = int(
        (df["Actual_Attrition"].astype(str) == "Yes").sum()
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Employees in dashboard",
        total_employees,
    )

    col2.metric(
        "High / Critical risk",
        high_critical_count,
    )

    col3.metric(
        "Critical risk",
        critical_count,
    )

    col4.metric(
        "Actual attrition in dataset",
        actual_attrition_count,
    )

    st.divider()

    # Risk distribution chart
    left, right = st.columns(2)

    with left:
        st.subheader("Risk Distribution")

        risk_counts = (
            df["Risk_Category"]
            .value_counts()
            .reindex(RISK_ORDER, fill_value=0)
        )

        st.bar_chart(risk_counts)

    with right:
        st.subheader("Highest-Risk Employees")

        preferred_columns = [
            "EmployeeNumber",
            "JobRole",
            "Department",
            "OverTime",
            "MonthlyIncome",
            "YearsAtCompany",
            "Risk_Score",
            "Risk_Category",
        ]

        display_columns = [
            column
            for column in preferred_columns
            if column in df.columns
        ]

        highest_risk = (
            df.sort_values(
                "Risk_Score",
                ascending=False,
            )[display_columns]
            .head(20)
        )

        st.dataframe(
            highest_risk,
            use_container_width=True,
            hide_index=True,
        )

    # Risk filters
    st.subheader("Explore Employees by Risk")

    selected_risks = st.multiselect(
        "Select risk categories",
        options=RISK_ORDER,
        default=["High", "Critical"],
        key="dashboard_risk_filter",
    )

    filtered_df = df[
        df["Risk_Category"].isin(selected_risks)
    ].sort_values(
        "Risk_Score",
        ascending=False,
    )

    st.write(f"Employees matching filter: {len(filtered_df)}")

    st.dataframe(
        filtered_df,
        use_container_width=True,
        hide_index=True,
    )

    st.download_button(
        label="Download Filtered Dashboard CSV",
        data=filtered_df.to_csv(index=False).encode("utf-8"),
        file_name="filtered_employee_attrition_risks.csv",
        mime="text/csv",
    )


# ============================================================
# 10. INDIVIDUAL EMPLOYEE PREDICTION
# ============================================================

elif page == "Individual Prediction":

    st.header("Individual Employee Risk Assessment")

    if model is None:

        st.error("The saved machine learning model could not be loaded.")

        if model_error:
            st.code(model_error)

        st.info(
            "Check models/best_attrition_model.joblib and ensure "
            "the scikit-learn version is compatible with the "
            "version used to train the model."
        )

    elif raw_df is None:

        st.error(
            "Original employee dataset not found. Check the data folder."
        )

    else:

        # Remove the target and non-model columns.
        feature_df = raw_df.drop(
            columns=["Attrition"] + DROP_COLUMNS,
            errors="ignore",
        )

        numeric_columns = feature_df.select_dtypes(
            include=["number"]
        ).columns.tolist()

        categorical_columns = feature_df.select_dtypes(
            include=["object", "string", "category"]
        ).columns.tolist()

        model_features = list(feature_df.columns)

        # Human-friendly labels for the form.
        friendly_labels = {
            "Age": "Age",
            "BusinessTravel": "Business Travel",
            "DailyRate": "Daily Rate",
            "Department": "Department",
            "DistanceFromHome": "Distance From Home",
            "Education": "Education Level (1–5)",
            "EducationField": "Education Field",
            "EnvironmentSatisfaction": "Environment Satisfaction",
            "Gender": "Gender",
            "HourlyRate": "Hourly Rate",
            "JobInvolvement": "Job Involvement",
            "JobLevel": "Job Level",
            "JobRole": "Job Role",
            "JobSatisfaction": "Job Satisfaction",
            "MaritalStatus": "Marital Status",
            "MonthlyIncome": "Monthly Income",
            "MonthlyRate": "Monthly Rate",
            "NumCompaniesWorked": "Previous Companies Worked",
            "OverTime": "Overtime",
            "PercentSalaryHike": "Salary Hike (%)",
            "PerformanceRating": "Performance Rating",
            "RelationshipSatisfaction": "Relationship Satisfaction",
            "StockOptionLevel": "Stock Option Level",
            "TotalWorkingYears": "Total Working Years",
            "TrainingTimesLastYear": "Training Sessions Last Year",
            "WorkLifeBalance": "Work-Life Balance",
            "YearsAtCompany": "Years at Company",
            "YearsInCurrentRole": "Years in Current Role",
            "YearsSinceLastPromotion": "Years Since Last Promotion",
            "YearsWithCurrManager": "Years with Current Manager",
        }

        input_values = {}

        with st.form("employee_prediction_form"):

            st.write(
                "Enter the employee details below. "
                "The required model inputs are organised into sections."
            )

            employee_id = st.text_input(
                "Employee Reference ID (optional)",
                help=(
                    "Used only to identify the saved prediction. "
                    "It is not passed to the model."
                ),
            )

            # ------------------------------------------------
            # Employee profile
            # ------------------------------------------------

            with st.expander(
                "1. Employee Profile",
                expanded=True,
            ):

                profile_fields = [
                    "Age",
                    "Gender",
                    "MaritalStatus",
                    "Department",
                    "Education",
                    "EducationField",
                    "BusinessTravel",
                ]

                columns = st.columns(2)

                for index, column in enumerate(profile_fields):

                    if column not in feature_df.columns:
                        continue

                    with columns[index % 2]:

                        label = friendly_labels.get(column, column)

                        if column in categorical_columns:

                            options = sorted(
                                feature_df[column]
                                .dropna()
                                .astype(str)
                                .unique()
                                .tolist()
                            )

                            input_values[column] = st.selectbox(
                                label,
                                options=options,
                                key=f"profile_{column}",
                            )

                        else:

                            values = pd.to_numeric(
                                feature_df[column],
                                errors="coerce",
                            ).dropna()

                            minimum = int(values.min())
                            maximum = int(values.max())
                            default = int(round(values.median()))

                            input_values[column] = st.number_input(
                                label,
                                min_value=minimum,
                                max_value=maximum,
                                value=min(
                                    max(default, minimum),
                                    maximum,
                                ),
                                step=1,
                                key=f"profile_{column}",
                            )

            # ------------------------------------------------
            # Work and compensation
            # ------------------------------------------------

            with st.expander(
                "2. Work and Compensation",
                expanded=True,
            ):

                work_fields = [
                    "JobRole",
                    "JobLevel",
                    "OverTime",
                    "TotalWorkingYears",
                    "YearsAtCompany",
                    "YearsInCurrentRole",
                    "YearsWithCurrManager",
                    "YearsSinceLastPromotion",
                    "NumCompaniesWorked",
                    "MonthlyIncome",
                    "DailyRate",
                    "HourlyRate",
                    "MonthlyRate",
                    "DistanceFromHome",
                    "PercentSalaryHike",
                    "PerformanceRating",
                    "StockOptionLevel",
                    "TrainingTimesLastYear",
                ]

                columns = st.columns(2)

                for index, column in enumerate(work_fields):

                    if column not in feature_df.columns:
                        continue

                    with columns[index % 2]:

                        label = friendly_labels.get(column, column)

                        if column in categorical_columns:

                            options = sorted(
                                feature_df[column]
                                .dropna()
                                .astype(str)
                                .unique()
                                .tolist()
                            )

                            input_values[column] = st.selectbox(
                                label,
                                options=options,
                                key=f"work_{column}",
                            )

                        else:

                            values = pd.to_numeric(
                                feature_df[column],
                                errors="coerce",
                            ).dropna()

                            minimum = int(values.min())
                            maximum = int(values.max())
                            default = int(round(values.median()))

                            input_values[column] = st.number_input(
                                label,
                                min_value=minimum,
                                max_value=max(minimum, maximum),
                                value=min(
                                    max(default, minimum),
                                    max(minimum, maximum),
                                ),
                                step=1,
                                key=f"work_{column}",
                            )

            # ------------------------------------------------
            # Satisfaction and work environment
            # ------------------------------------------------

            with st.expander(
                "3. Satisfaction and Work Environment",
                expanded=False,
            ):

                satisfaction_fields = [
                    "EnvironmentSatisfaction",
                    "JobInvolvement",
                    "JobSatisfaction",
                    "RelationshipSatisfaction",
                    "WorkLifeBalance",
                ]

                columns = st.columns(2)

                for index, column in enumerate(satisfaction_fields):

                    if column not in feature_df.columns:
                        continue

                    with columns[index % 2]:

                        values = pd.to_numeric(
                            feature_df[column],
                            errors="coerce",
                        ).dropna()

                        minimum = int(values.min())
                        maximum = int(values.max())
                        default = int(round(values.median()))

                        input_values[column] = st.number_input(
                            friendly_labels.get(column, column),
                            min_value=minimum,
                            max_value=max(minimum, maximum),
                            value=min(
                                max(default, minimum),
                                max(minimum, maximum),
                            ),
                            step=1,
                            key=f"satisfaction_{column}",
                        )

            # ------------------------------------------------
            # Remaining model inputs
            # ------------------------------------------------

            remaining_fields = [
                column
                for column in model_features
                if column not in input_values
            ]

            if remaining_fields:

                with st.expander(
                    "4. Other Required Model Inputs",
                    expanded=False,
                ):

                    columns = st.columns(2)

                    for index, column in enumerate(remaining_fields):

                        with columns[index % 2]:

                            label = friendly_labels.get(column, column)

                            if column in categorical_columns:

                                options = sorted(
                                    feature_df[column]
                                    .dropna()
                                    .astype(str)
                                    .unique()
                                    .tolist()
                                )

                                input_values[column] = st.selectbox(
                                    label,
                                    options=options,
                                    key=f"other_{column}",
                                )

                            else:

                                values = pd.to_numeric(
                                    feature_df[column],
                                    errors="coerce",
                                ).dropna()

                                minimum = float(values.min())
                                maximum = float(values.max())
                                default = float(values.median())

                                if pd.api.types.is_integer_dtype(
                                    feature_df[column].dtype
                                ):

                                    input_values[column] = st.number_input(
                                        label,
                                        min_value=int(minimum),
                                        max_value=max(
                                            int(minimum),
                                            int(maximum),
                                        ),
                                        value=min(
                                            max(
                                                int(round(default)),
                                                int(minimum),
                                            ),
                                            max(
                                                int(minimum),
                                                int(maximum),
                                            ),
                                        ),
                                        step=1,
                                        key=f"other_{column}",
                                    )

                                else:

                                    input_values[column] = st.number_input(
                                        label,
                                        min_value=minimum,
                                        max_value=max(minimum, maximum),
                                        value=min(
                                            max(default, minimum),
                                            max(minimum, maximum),
                                        ),
                                        step=0.1,
                                        key=f"other_{column}",
                                    )

            save_to_mongodb = st.checkbox(
                "Save this prediction to MongoDB"
            )

            submitted = st.form_submit_button(
                "Calculate Attrition Risk",
                type="primary",
            )

        # ----------------------------------------------------
        # Process submitted prediction
        # ----------------------------------------------------

        if submitted:

            try:

                # Preserve the original training feature order.
                employee_data = pd.DataFrame(
                    [
                        [
                            input_values[column]
                            for column in model_features
                        ]
                    ],
                    columns=model_features,
                )

                probabilities = model.predict_proba(employee_data)[0]
                classes = list(model.classes_)

                if "Yes" not in classes:
                    st.error(
                        "The model does not contain the expected "
                        "'Yes' attrition class. Check the training labels."
                    )
                    st.stop()

                yes_index = classes.index("Yes")
                probability = float(probabilities[yes_index])

                risk_score = round(probability * 100, 2)
                risk_category = get_risk_category(risk_score)
                predicted_attrition = str(
                    model.predict(employee_data)[0]
                )

                st.divider()
                st.subheader("Prediction Result")

                metric1, metric2, metric3 = st.columns(3)

                metric1.metric(
                    "Estimated Attrition Probability",
                    f"{risk_score:.2f}%",
                )

                metric2.metric(
                    "Risk Category",
                    risk_category,
                )

                metric3.metric(
                    "Predicted Attrition",
                    predicted_attrition,
                )

                st.progress(
                    min(max(probability, 0.0), 1.0)
                )

                st.caption(
                    "The probability is a model estimate, not a certainty. "
                    "Use it for confidential, fair and supportive review, "
                    "not as the sole basis for employment decisions."
                )

                prediction_record = {
                    "created_at": datetime.now(
                        timezone.utc
                    ).isoformat(),
                    "employee_reference": employee_id.strip() or None,
                    "attrition_probability": probability,
                    "risk_score": risk_score,
                    "risk_category": risk_category,
                    "predicted_attrition": predicted_attrition,
                    "model_name": "best_attrition_model",
                }

                with st.expander("View Submitted Feature Values"):

                    st.dataframe(
                        employee_data,
                        use_container_width=True,
                        hide_index=True,
                    )

                if save_to_mongodb:

                    saved, error = save_prediction(
                        prediction_record
                    )

                    if saved:
                        st.success(
                            "Prediction successfully saved to MongoDB."
                        )
                    else:
                        st.error(
                            error or "Could not save prediction."
                        )

            except Exception as exc:

                st.error(f"Prediction failed: {exc}")

                st.caption(
                    "If the error mentions LogisticRegression or "
                    "'multi_class', check the scikit-learn version "
                    "used to load the saved model. Retraining the model "
                    "in the current environment may be necessary."
                )


# ============================================================
# 11. MONGODB PREDICTION HISTORY
# ============================================================

elif page == "Prediction History":

    st.header("Saved Prediction History")

    if st.button("Refresh Prediction History"):

        st.cache_data.clear()
        st.rerun()

    history, history_error = load_prediction_history(limit=100)

    if history is None:

        st.warning(
            "Prediction history is unavailable because MongoDB "
            "could not be reached."
        )

        st.caption(
            history_error
            or "Check your MongoDB connection and configuration."
        )

        st.code(
            'MONGODB_URI = "mongodb://localhost:27017"',
            language="python",
        )

    elif history.empty:

        st.info(
            "No saved predictions found yet. Make a prediction "
            "and enable the MongoDB save option."
        )

    else:

        # Summary metrics
        st.subheader("History Summary")

        total_predictions = len(history)

        average_score = (
            pd.to_numeric(
                history["risk_score"],
                errors="coerce",
            ).mean()
            if "risk_score" in history.columns
            else 0
        )

        latest_score = (
            pd.to_numeric(
                history["risk_score"],
                errors="coerce",
            ).iloc[0]
            if "risk_score" in history.columns
            else 0
        )

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Recent Predictions Loaded",
            total_predictions,
        )

        col2.metric(
            "Average Risk Score",
            f"{average_score:.2f}%",
        )

        col3.metric(
            "Latest Risk Score",
            f"{latest_score:.2f}%",
        )

        st.subheader("Previous Predictions")

        st.dataframe(
            history,
            use_container_width=True,
            hide_index=True,
        )

        # Trend chart
        if (
            "created_at" in history.columns
            and "risk_score" in history.columns
        ):

            chart_df = history.copy()

            chart_df["created_at"] = pd.to_datetime(
                chart_df["created_at"],
                errors="coerce",
            )

            chart_df["risk_score"] = pd.to_numeric(
                chart_df["risk_score"],
                errors="coerce",
            )

            chart_df = chart_df.dropna(
                subset=["created_at", "risk_score"]
            ).sort_values("created_at")

            if not chart_df.empty:

                st.subheader("Risk Scores Over Time")

                trend_df = chart_df.set_index(
                    "created_at"
                )[["risk_score"]]

                st.line_chart(trend_df)

        st.download_button(
            label="Download Prediction History CSV",
            data=history.to_csv(index=False).encode("utf-8"),
            file_name="employee_attrition_prediction_history.csv",
            mime="text/csv",
        )


# ============================================================
# 12. FOOTER
# ============================================================

st.divider()

st.caption(
    "Employee Attrition Risk Scoring & Prioritisation | "
    "Educational decision-support prototype. Model estimates may "
    "be inaccurate and must not replace human judgment, employee "
    "privacy protections, or fair employment practices."
)
