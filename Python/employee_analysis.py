import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path

# Project folder locations
BASE_DIR = Path(__file__).resolve().parent.parent

DATASET_PATH = (
    BASE_DIR / "Dataset" /
    "original_employee_attrition.csv"
)

OUTPUT_PATH = BASE_DIR / "Dataset"
SCREENSHOT_PATH = BASE_DIR / "Screenshots"

SCREENSHOT_PATH.mkdir(exist_ok=True)

# Load dataset
df = pd.read_csv(DATASET_PATH)

print("EMPLOYEE ATTRITION ANALYSIS")
print("=" * 40)

print("\nFirst 5 Records:")
print(df.head())

print("\nDataset Shape:")
print(df.shape)

print("\nColumn Names:")
print(df.columns.tolist())

print("\nDATASET INFORMATION")

print(df.info())

print("\nSTATISTICAL SUMMARY")

print(df.describe())

print("\nMISSING VALUES")

print(df.isnull().sum())

print("\nDUPLICATE RECORDS")

print(df.duplicated().sum())

print("\nATTRITION DISTRIBUTION")

print(df["Attrition"].value_counts())

print("=" * 40)

# Create a working copy
df_clean = df.copy()

# Remove duplicate rows
df_clean = df_clean.drop_duplicates()

# Check missing values
print("\nMissing Values After Checking:")
print(df_clean.isnull().sum())

# Check missing tenure
print("\nMissing YearsAtCompany:")
print(df_clean["YearsAtCompany"].isnull().sum())

# Check invalid negative tenure
print("\nNegative Tenure Values:")
print((df_clean["YearsAtCompany"] < 0).sum())

# Remove rows with missing critical fields
df_clean = df_clean.dropna(
    subset=[
        "EmployeeNumber",
        "Department",
        "YearsAtCompany",
        "MonthlyIncome",
        "Attrition"
    ]
)

# Convert numeric columns
df_clean["YearsAtCompany"] = pd.to_numeric(
    df_clean["YearsAtCompany"],
    errors="coerce"
)

df_clean["MonthlyIncome"] = pd.to_numeric(
    df_clean["MonthlyIncome"],
    errors="coerce"
)

df_clean = df_clean.dropna(
    subset=["YearsAtCompany", "MonthlyIncome"]
)

print("\nCleaned Dataset Shape:")
print(df_clean.shape)

df_clean["Salary_Band"] = pd.qcut(
    df_clean["MonthlyIncome"],
    q=4,
    labels=[
        "Low",
        "Medium",
        "High",
        "Very High"
    ],
    duplicates="drop"
)

print("\nSalary Band Distribution:")
print(df_clean["Salary_Band"].value_counts())

df_clean["Tenure_Group"] = pd.cut(
    df_clean["YearsAtCompany"],
    bins=[-1, 2, 5, 10, float("inf")],
    labels=[
        "0-2 Years",
        "3-5 Years",
        "6-10 Years",
        "10+ Years"
    ]
)

print("\nTenure Group Distribution:")
print(df_clean["Tenure_Group"].value_counts())

Q1 = df_clean["MonthlyIncome"].quantile(0.25)

Q3 = df_clean["MonthlyIncome"].quantile(0.75)

IQR = Q3 - Q1

lower_limit = Q1 - 1.5 * IQR

upper_limit = Q3 + 1.5 * IQR

outliers = df_clean[
    (df_clean["MonthlyIncome"] < lower_limit) |
    (df_clean["MonthlyIncome"] > upper_limit)
]

print("\nSALARY OUTLIER ANALYSIS")

print("Lower Limit:", lower_limit)
print("Upper Limit:", upper_limit)

print("Number of Salary Outliers:", len(outliers))

department_counts = df_clean[
    "Department"
].value_counts()

single_employee_departments = (
    department_counts[department_counts == 1]
)

print("\nSINGLE EMPLOYEE DEPARTMENT CHECK")

print(single_employee_departments)

df_clean["Attrition_Flag"] = (
    df_clean["Attrition"].map({
        "Yes": 1,
        "No": 0
    })
)

total_employees = len(df_clean)

employees_left = (
    df_clean["Attrition_Flag"].sum()
)

attrition_rate = (
    employees_left / total_employees
) * 100

print("\nOVERALL ATTRITION")

print("Total Employees:", total_employees)

print("Employees Left:", employees_left)

print("Attrition Rate:", round(attrition_rate, 2), "%")

department_analysis = (
    df_clean.groupby("Department")
    .agg(
        Total_Employees=("EmployeeNumber", "count"),
        Employees_Left=("Attrition_Flag", "sum"),
        Attrition_Rate=("Attrition_Flag", "mean")
    )
)

department_analysis["Attrition_Rate"] *= 100

print("\nATTRITION BY DEPARTMENT")

print(department_analysis)

tenure_analysis = (
    df_clean.groupby(
        "Tenure_Group",
        observed=False
    )
    .agg(
        Total_Employees=("EmployeeNumber", "count"),
        Employees_Left=("Attrition_Flag", "sum"),
        Attrition_Rate=("Attrition_Flag", "mean")
    )
)

tenure_analysis["Attrition_Rate"] *= 100

print("\nATTRITION BY TENURE")

print(tenure_analysis)

salary_analysis = (
    df_clean.groupby(
        "Salary_Band",
        observed=False
    )
    .agg(
        Total_Employees=("EmployeeNumber", "count"),
        Employees_Left=("Attrition_Flag", "sum"),
        Attrition_Rate=("Attrition_Flag", "mean")
    )
)

salary_analysis["Attrition_Rate"] *= 100

print("\nATTRITION BY SALARY BAND")

print(salary_analysis)

sns.set_theme(style="whitegrid")

# Graph 1: Attrition by Department

plt.figure(figsize=(9, 5))

sns.barplot(
    x=department_analysis.index,
    y=department_analysis["Attrition_Rate"]
)

plt.title("Employee Attrition Rate by Department")

plt.xlabel("Department")

plt.ylabel("Attrition Rate (%)")

plt.tight_layout()

plt.savefig(
    SCREENSHOT_PATH / "department_attrition.png"
)

plt.show()


# Graph 2: Attrition by Tenure

plt.figure(figsize=(9, 5))

sns.barplot(
    x=tenure_analysis.index.astype(str),
    y=tenure_analysis["Attrition_Rate"]
)

plt.title("Employee Attrition Rate by Tenure")

plt.xlabel("Years at Company")

plt.ylabel("Attrition Rate (%)")

plt.xticks(rotation=20)

plt.tight_layout()

plt.savefig(
    SCREENSHOT_PATH / "tenure_attrition.png"
)

plt.show()


# Graph 3: Attrition by Salary

plt.figure(figsize=(9, 5))

sns.barplot(
    x=salary_analysis.index.astype(str),
    y=salary_analysis["Attrition_Rate"]
)

plt.title("Employee Attrition Rate by Salary Band")

plt.xlabel("Salary Band")

plt.ylabel("Attrition Rate (%)")

plt.tight_layout()

plt.savefig(
    SCREENSHOT_PATH / "salary_attrition.png"
)

plt.show()


# Graph 4: Attrition by Gender

gender_analysis = (
    df_clean.groupby("Gender")["Attrition_Flag"].mean() * 100
)

plt.figure(figsize=(7, 5))

sns.barplot(
    x=gender_analysis.index,
    y=gender_analysis.values
)

plt.title("Employee Attrition Rate by Gender")

plt.xlabel("Gender")

plt.ylabel("Attrition Rate (%)")

plt.tight_layout()

plt.savefig(
    SCREENSHOT_PATH / "gender_attrition.png"
)

plt.show()

cleaned_file = (
    OUTPUT_PATH / "cleaned_employee_attrition.csv"
)

df_clean.to_csv(
    cleaned_file,
    index=False
)

print("\nCleaned dataset exported successfully!")

print(cleaned_file)

sql_columns = [
    "EmployeeNumber",
    "Age",
    "Gender",
    "Department",
    "JobRole",
    "MonthlyIncome",
    "YearsAtCompany",
    "OverTime",
    "Attrition",
    "Salary_Band",
    "Tenure_Group"
]

sql_df = df_clean[sql_columns].copy()

sql_df.to_csv(
    OUTPUT_PATH / "oracle_employee_data.csv",
    index=False
)

print("Oracle CSV exported successfully!")