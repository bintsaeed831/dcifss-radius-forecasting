import pandas as pd
import numpy as np

# ============================================================
# 1. Load METR-LA dataset
# ============================================================

input_file = "METR-LA.csv"

df = pd.read_csv(input_file)

print("Original shape:", df.shape)
print("\nColumns:")
print(df.columns.tolist())


# ============================================================
# 2. Basic information
# ============================================================

print("\n--- Dataset Information ---")
df.info()

print("\n--- First 5 Rows ---")
print(df.head())


# ============================================================
# 3. Check missing values
# ============================================================

print("\n--- Missing Values ---")

missing_report = pd.DataFrame({
    "Missing_Count": df.isnull().sum(),
    "Missing_Percentage": (
        df.isnull().sum() / len(df) * 100
    )
})

print(
    missing_report[
        missing_report["Missing_Count"] > 0
    ]
)


# ============================================================
# 4. Replace infinite values with NaN
# ============================================================

df = df.replace([np.inf, -np.inf], np.nan)


# ============================================================
# 5. Check duplicate rows
# ============================================================

duplicate_count = df.duplicated().sum()

print("\n--- Duplicate Rows ---")
print("Duplicate rows:", duplicate_count)


# ============================================================
# 6. Remove exact duplicate rows
# ============================================================

df = df.drop_duplicates()

print("Shape after removing duplicates:", df.shape)


# ============================================================
# 7. Convert numeric-looking columns to numeric
# ============================================================

for col in df.columns:

    converted = pd.to_numeric(
        df[col],
        errors="coerce"
    )

    if converted.notna().mean() > 0.90:
        df[col] = converted


# ============================================================
# 8. Check data types
# ============================================================

print("\n--- Data Types ---")
print(df.dtypes)


# ============================================================
# 9. Handle missing values
# ============================================================

numeric_columns = df.select_dtypes(
    include=np.number
).columns

categorical_columns = df.select_dtypes(
    exclude=np.number
).columns


# Numeric columns → median
for col in numeric_columns:

    if df[col].isnull().sum() > 0:

        median_value = df[col].median()

        df[col] = df[col].fillna(median_value)


# Categorical columns → mode
for col in categorical_columns:

    if df[col].isnull().sum() > 0:

        mode_value = df[col].mode()

        if len(mode_value) > 0:
            df[col] = df[col].fillna(
                mode_value.iloc[0]
            )


# ============================================================
# 10. Check remaining missing values
# ============================================================

remaining_missing = df.isnull().sum().sum()

print("\n--- Remaining Missing Values ---")
print("Total:", remaining_missing)


# ============================================================
# 11. Check constant columns
# ============================================================

constant_columns = [
    col
    for col in df.columns
    if df[col].nunique(dropna=False) <= 1
]

print("\n--- Constant Columns ---")
print(constant_columns)


# ============================================================
# 12. Remove constant columns
# ============================================================

if constant_columns:

    df = df.drop(
        columns=constant_columns
    )

print(
    "\nShape after removing constant columns:",
    df.shape
)


# ============================================================
# 13. Statistical summary
# ============================================================

print("\n--- Statistical Summary ---")

print(
    df.describe(
        include="all"
    ).T
)


# ============================================================
# 14. Outlier detection using IQR
# ============================================================

print("\n--- Outlier Report ---")

outlier_report = {}

for col in df.select_dtypes(
    include=np.number
).columns:

    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)

    IQR = Q3 - Q1

    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR

    outliers = (
        (df[col] < lower_bound) |
        (df[col] > upper_bound)
    ).sum()

    outlier_report[col] = outliers


outlier_report = pd.Series(
    outlier_report
).sort_values(
    ascending=False
)

print(outlier_report)


# ============================================================
# IMPORTANT:
# Outliers are NOT automatically removed.
# Traffic measurements can contain legitimate extremes.
# ============================================================


# ============================================================
# 15. Final validation
# ============================================================

print("\n--- Final Validation ---")

print(
    "Rows:",
    len(df)
)

print(
    "Columns:",
    len(df.columns)
)

print(
    "Duplicate rows:",
    df.duplicated().sum()
)

print(
    "Missing values:",
    df.isnull().sum().sum()
)

print(
    "Infinite values:",
    np.isinf(
        df.select_dtypes(
            include=np.number
        )
    ).sum().sum()
)


# ============================================================
# 16. Save cleaned METR-LA dataset
# ============================================================

output_file = "METR-LA_cleaned.csv"

df.to_csv(
    output_file,
    index=False
)

print("\n======================================")
print("Cleaning completed successfully!")
print("Output file:", output_file)
print("Final shape:", df.shape)
print("======================================")


# ============================================================
# 17. Google Colab download
# ============================================================

try:

    from google.colab import files

    files.download(output_file)

except ImportError:

    print(
        "\nIf you are using Jupyter Notebook locally, "
        "the cleaned file is saved in the current folder."
    )