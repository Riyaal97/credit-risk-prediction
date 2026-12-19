import pandas as pd
import seaborn as sns
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)


def evaluation_model(name, model, X_train, X_test, y_train, y_test, feature_type):

    model.fit(X_train, y_train)


    predictions = model.predict(X_test)


    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(y_test, predictions)
    recall = recall_score(y_test, predictions)
    f1 = f1_score(y_test, predictions)

    print(f"{name}: {feature_type}")

    print(f"Accuracy: {accuracy:.2f}")
    print(f"Precision: {precision:.2f}")
    print(f"Recall: {recall:.2f}")
    print(f"F1-Score: {f1:.2f}")


    conf_matrix = confusion_matrix(y_test, predictions)


    plt.figure(figsize=(10, 9))

    sns.heatmap(
        conf_matrix,
        annot=True,
        fmt="d",
        cmap="viridis"
    )

    plt.title(f"Confusion Matrix - {name} ({feature_type})")
    plt.xlabel("Predicted Values")
    plt.ylabel("Actual Values")
    plt.show()


    print("\nClassification Report:\n")
    print(classification_report(y_test, predictions))


    return [name, feature_type, accuracy, precision, recall, f1]


df = pd.read_csv("credit_risk_dataset.csv")


print("Dataset Shape:")
print(df.shape)

print("\n")


print("Dataset Columns:")
print(df.head().columns)

print("\n")


print("Dataset Info:")
print(df.info())

print("\n")


print("Dataset Description:")
print(df.describe())

print("\n")


print("Missing Values in each Column:")
print(df.isnull().sum())

print("\n")


plt.figure(figsize=(10, 9))


sns.countplot(x="loan_status", data=df)


plt.title("Distribution of Loan Status")
plt.xlabel("Loan Status")
plt.ylabel("Count")
plt.show()


plt.figure(figsize=(10, 9))


numeric_df = df.select_dtypes(include=["int64", "float64"])


sns.heatmap(
    numeric_df.corr(),
    annot=True,
    cmap="viridis",
    fmt=".2f"
)


plt.title("Correlation Heatmap")
plt.show()


plt.figure(figsize=(10, 9))


plt.subplot(2, 1, 1)
sns.boxplot(x=df["person_income"])
plt.title("Boxplot of Person Income")

plt.subplot(2, 1, 2)
sns.boxplot(x=df["loan_amnt"])
plt.title("Boxplot of Loan Amount")


plt.tight_layout()
plt.show()


plt.figure(figsize=(10, 9))


plt.subplot(1, 2, 1)
sns.histplot(df['person_age'], bins=20, kde=True)
plt.title("Histogram of Person Age")

plt.subplot(1, 2, 2)
sns.histplot(df["loan_int_rate"], bins=20, kde=True)
plt.title("Histogram of Loan Interest Rate")


plt.tight_layout()
plt.show()

print(f"Original Shape: {df.shape}")


print("\nMissing Values in Each Column: ")
print(df.isnull().sum())


num_cols = ["loan_int_rate", "person_emp_length"]

for col in num_cols:
    df[col] = df[col].fillna(df[col].median())


print("\nMissing values after treatment:")
print(df[num_cols].isnull().sum())


duplicated_before = df.duplicated().sum()
print(f"\nDuplicate Rows before Removal: {duplicated_before}")

df = df.drop_duplicates()

duplicated_after = df.duplicated().sum()
print(f"\nDuplicate Rows after Removal: {duplicated_after}")


outlier_columns = ["person_age", "person_income", "loan_amnt"]


for col in outlier_columns:
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1

    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR

    df = df[(df[col] >= lower) & (df[col] <= upper)]


categorical_columns = [
    "person_home_ownership",
    "loan_intent",
    "loan_grade",
    "cb_person_default_on_file"
]


lblEncode = LabelEncoder()


for col in categorical_columns:
    df[col] = lblEncode.fit_transform(df[col])

print("\nCategorical features encoded successfully.")


X = df.drop("loan_status", axis=1)
y= df["loan_status"]

numerical_columns = [
    "person_age",
    "person_income",
    "person_emp_length",
    "loan_amnt",
    "loan_int_rate",
    "loan_percent_income",
    "cb_person_cred_hist_length"
]

scaler = StandardScaler()

X[numerical_columns] = scaler.fit_transform(X[numerical_columns])

print("\nFeature Scaling is successfully completed.")


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)


pca = PCA()
X_pca = pca.fit_transform(X)


explained_variance = pca.explained_variance_ratio_

print("\nExplained Variance Ratio found in each Principal Component:")

for i, variance in enumerate(explained_variance, start=1):
    print(f"PC {i}: {variance:.2f}")

cumulative_variance = np.cumsum(explained_variance)

print("\nCumulative Explained Variance:")


for i, cum_variance in enumerate(cumulative_variance, start=1):
    print(f"PC 1 to PC {i}: {cum_variance:.2f}")

plt.figure(figsize=(10, 9))

plt.plot(
    range(1, len(cumulative_variance) + 1),
    cumulative_variance,
    marker="o"
)

plt.axhline(y=0.90, c="r", ls="--", label="90% Variance")
plt.axhline(y=0.95, c="g", ls="--", label="95% Variance")

plt.xlabel("Number of Principal Components")
plt.ylabel("Cumulative Explained Variance")
plt.title("Cumulative Explained Variance by PCA Components")
plt.legend()
plt.grid(True)
plt.show()


num_components_90 = np.argmax(cumulative_variance >= 0.90) + 1
num_components_95 = np.argmax(cumulative_variance >= 0.95) + 1

print(f"\nNumber of components that retain at least 90% variance: {num_components_90}")
print(f"Number of components that retain at least 95% variance: {num_components_95}")


selected_components = num_components_95

print(f"\nSelected Number of Components: {selected_components}")


pca_final = PCA(n_components=selected_components)


X_pca = pca_final.fit_transform(X)


pca_columns = [f"PC {i}" for i in range(1, selected_components + 1)]

X_pca_df = pd.DataFrame(X_pca, columns=pca_columns)

print(f"\nPCA-Transformed Dataset Shape: {X_pca_df.shape}")
print(X_pca_df.head())


pca_final.fit(X_train)

X_train_pca = pca_final.transform(X_train)
X_test_pca = pca_final.transform(X_test)


models = {
    "Logistic Regression": LogisticRegression(random_state=42),
    "KNN": KNeighborsClassifier(n_neighbors=5),
    "Decision Tree": DecisionTreeClassifier(random_state=42)
}


results = []


for name, model in models.items():
    result = evaluation_model(name, model, X_train, X_test, y_train, y_test, "Original Features")

    results.append(result)


for name, model in models.items():
    result = evaluation_model(name, model, X_train_pca, X_test_pca, y_train, y_test, "PCA Features")

    results.append(result)

results_df = pd.DataFrame(
    results,
    columns=[
        "Model",
        "Feature_Type",
        "Accuracy",
        "Precision",
        "Recall",
        "F1-Score"
    ]
)


print("\nPerformance Comparison Table:\n")
print(results_df)


best_model_row = results_df.loc[results_df["F1-Score"].idxmax()]

print("Best Model Selected After Comparison:\n")
print(best_model_row)

model_name = best_model_row["Model"]
feature_type = best_model_row["Feature_Type"]


if feature_type == "PCA Features":
    X_train_selected = X_train_pca
    X_test_selected = X_test_pca
else:
    X_train_selected = X_train
    X_test_selected = X_test


if model_name == "Decision Tree":
    model = DecisionTreeClassifier(random_state=42)

    parameters = {
        "max_depth": [3, 5, 10],
        "min_samples_split": [2, 5, 10]
    }
elif model_name == "KNN":
    model = KNeighborsClassifier()

    parameters = {
        "n_neighbors": [3, 5, 7, 9]
    }
else:
    model = LogisticRegression(random_state=42)

    parameters = {
        "C": [0.01, 0.1, 1, 10]
    }


model.fit(X_train_selected, y_train)

predictions = model.predict(X_test_selected)

f1score = f1_score(y_test, predictions)

print(f"\nF1-Score Before Tuning the Model: {f1score:.2f}")


grid = GridSearchCV(
    model,
    parameters,
    cv=5,
    scoring="f1"
)

grid.fit(X_train_selected, y_train)

print(f"\nBest Parameters: {grid.best_params_}")


best_model = grid.best_estimator_
predictions_after_tune = best_model.predict(X_test_selected)

f1score_after_tune = f1_score(y_test, predictions_after_tune)

print(f"\nF1-Score After Tuning: {f1score_after_tune:.2f}")


print(f"\nImprovement: {(f1score_after_tune - f1score):.2f}")