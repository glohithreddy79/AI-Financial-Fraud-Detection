
import streamlit as st
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, precision_score
from sklearn.metrics import recall_score, f1_score, confusion_matrix


st.set_page_config(page_title="AI Financial Fraud Detection")

st.title("AI-Based Financial Fraud Detection System")

st.write(
    "Upload a financial transaction dataset to identify "
    "potentially fraudulent transactions using Machine Learning."
)

uploaded_file = st.file_uploader(
    "Upload Transaction Dataset (CSV)",
    type=["csv"]
)

if uploaded_file is not None:

    data = pd.read_csv(uploaded_file)

    st.subheader("Dataset Preview")
    st.dataframe(data.head())

    st.write("Total Transactions:", len(data))

    target_column = st.selectbox(
        "Select the target column",
        data.columns
    )

    class_values = data[target_column].dropna().unique()

    if len(class_values) == 2:

        fraud_class = st.selectbox(
            "Select the value representing Fraud",
            class_values
        )

        if st.button("Detect Fraud"):

            if data[target_column].isnull().any():
                st.error(
                    "Please remove rows with missing target values "
                    "and upload the dataset again."
                )

            else:

                X = data.drop(columns=[target_column])

                y = (
                    data[target_column].astype(str)
                    == str(fraud_class)
                ).astype(int)

                if y.value_counts().min() < 2:
                    st.error(
                        "Each class must contain at least "
                        "two transactions."
                    )

                else:

                    numeric_columns = X.select_dtypes(
                        include=["number"]
                    ).columns

                    categorical_columns = X.select_dtypes(
                        exclude=["number"]
                    ).columns

                    numeric_pipeline = Pipeline([
                        ("imputer", SimpleImputer(strategy="median"))
                    ])

                    categorical_pipeline = Pipeline([
                        ("imputer", SimpleImputer(
                            strategy="most_frequent"
                        )),
                        ("encoder", OneHotEncoder(
                            handle_unknown="ignore"
                        ))
                    ])

                    preprocessing = ColumnTransformer([
                        ("numeric", numeric_pipeline, numeric_columns),
                        ("categorical", categorical_pipeline,
                         categorical_columns)
                    ])

                    model = Pipeline([
                        ("preprocessing", preprocessing),
                        ("classifier", RandomForestClassifier(
                            n_estimators=100,
                            class_weight="balanced",
                            random_state=42,
                            n_jobs=-1
                        ))
                    ])

                    X_train, X_test, y_train, y_test = train_test_split(
                        X,
                        y,
                        test_size=0.2,
                        random_state=42,
                        stratify=y
                    )

                    model.fit(X_train, y_train)

                    predictions = model.predict(X_test)

                    probabilities = model.predict_proba(X_test)[:, 1]

                    accuracy = accuracy_score(y_test, predictions)
                    precision = precision_score(
                        y_test, predictions, zero_division=0
                    )
                    recall = recall_score(
                        y_test, predictions, zero_division=0
                    )
                    f1 = f1_score(
                        y_test, predictions, zero_division=0
                    )

                    st.subheader("Fraud Detection Results")

                    col1, col2 = st.columns(2)

                    col1.metric(
                        "Accuracy",
                        f"{accuracy * 100:.2f}%"
                    )

                    col2.metric(
                        "Fraud Detected",
                        int(predictions.sum())
                    )

                    col3, col4 = st.columns(2)

                    col3.metric(
                        "Precision",
                        f"{precision * 100:.2f}%"
                    )

                    col4.metric(
                        "Recall",
                        f"{recall * 100:.2f}%"
                    )

                    st.subheader("Confusion Matrix")

                    matrix = confusion_matrix(
                        y_test, predictions
                    )

                    st.dataframe(
                        pd.DataFrame(
                            matrix,
                            index=["Actual Legitimate", "Actual Fraud"],
                            columns=["Predicted Legitimate", "Predicted Fraud"]
                        )
                    )

                    results = X_test.copy()

                    results["Actual Status"] = y_test.map({
                        0: "Legitimate",
                        1: "Fraud"
                    })

                    results["Predicted Status"] = [
                        "Fraud" if value == 1 else "Legitimate"
                        for value in predictions
                    ]

                    results["Fraud Probability (%)"] = (
                        probabilities * 100
                    ).round(2)

                    st.subheader("Transaction Analysis")

                    st.dataframe(results)

                    csv = results.to_csv(index=False).encode("utf-8")

                    st.download_button(
                        "Download Detection Results",
                        data=csv,
                        file_name="fraud_detection_results.csv",
                        mime="text/csv"
                    )

                    st.success(
                        "Financial transaction analysis completed!"
                    )

    else:
        st.warning(
            "The selected target column must contain exactly "
            "two different classes."
        )

else:
    st.info("Please upload a CSV transaction dataset to begin.")
