
import pandas as pd
import numpy as np

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer


# Columns that must not enter unsupervised training
EXCLUDED_COLUMNS = [
    "id",
    "label",
    "attack_cat"
]


def clean_data(df):

    df = df.copy()

    # Standardize column names
    df.columns = (
        df.columns
        .str.strip()
        .str.lower()
    )

    # Remove identifier and evaluation columns
    X = df.drop(
        columns=EXCLUDED_COLUMNS,
        errors="ignore"
    )

    # Replace infinite values
    X = X.replace(
        [np.inf, -np.inf],
        np.nan
    )

    # Remove fully empty columns
    X = X.dropna(
        axis=1,
        how="all"
    )

    # Identify feature types
    categorical_columns = (
        X.select_dtypes(
            include=["object", "category"]
        ).columns.tolist()
    )

    numerical_columns = (
        X.select_dtypes(
            include=np.number
        ).columns.tolist()
    )

    return (
        X,
        numerical_columns,
        categorical_columns
    )


def build_preprocessor(
    numerical_columns,
    categorical_columns
):

    numerical_pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(strategy="median")
        ),
        (
            "scaler",
            StandardScaler()
        )
    ])

    categorical_pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(strategy="most_frequent")
        ),
        (
            "encoder",
            OneHotEncoder(
                handle_unknown="ignore"
            )
        )
    ])

    preprocessor = ColumnTransformer([
        (
            "numerical",
            numerical_pipeline,
            numerical_columns
        ),
        (
            "categorical",
            categorical_pipeline,
            categorical_columns
        )
    ])

    return preprocessor
