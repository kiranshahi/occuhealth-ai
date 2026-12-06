import zipfile
import pandas as pd
import numpy as np

# Load csv file from zip file.
def load_dataset(zip_path, csv_name):
    with zipfile.ZipFile(zip_path) as z:
        with z.open(csv_name) as file:
            return pd.read_csv(file, low_memory=False)

# Generate a dataset profiling summary
def dataset_summary(df):
    return pd.DataFrame({
        "data_type": df.dtypes,
        "unique_values": df.nunique(),
        "missing_values": df.isnull().sum(),
        "missing_percentage": df.isnull().mean() * 100
    }).sort_values("missing_percentage", ascending=False)


def clean_binary(series):
    return series.map({1: 1, 2: 0})


def preprocess_2015(df):
    df = df[df["DOINGLWA"] == 1].copy()

    mapping = {
        "AGE_P": "age",
        "SEX": "sex",
        "SMKSTAT2": "smoking_status",
        "AASMEV": "asthma_history",
        "COPDEV": "copd",
        "HYPEV": "hypertension",
        "DIBEV": "diabetes",
        "WKDAYR": "days_missed_work",
        "WTFA_SA": "survey_weight",
        "STRAT_P": "survey_stratum",
        "PSU_P": "survey_psu"
    }

    # Convert raw BMI into comparable categories
    bmi = df["BMI"].where(df["BMI"].between(1, 9995)) / 100
    df["bmi_category"] = pd.cut(bmi, bins=[0, 18.5, 25, 30, np.inf], labels=[1, 2, 3, 4], right=False)
    df = df[ 
        list(mapping.keys()) + ["bmi_category"]
    ].rename(columns=mapping)

    df["days_missed_work"] = ( df["days_missed_work"].where(df["days_missed_work"].between(0, 366)).clip(upper=130))
    df["year"] = 2015

    return clean_common_features(df)


def preprocess_2025(df):
    df = df[df["EMPLASTWK_A"] == 1].copy()

    mapping = {
        "AGEP_A": "age",
        "SEX_A": "sex",
        "BMICAT_A": "bmi_category",
        "SMKCIGST_A": "smoking_status",
        "ASEV_A": "asthma_history",
        "COPDEV_A": "copd",
        "HYPEV_A": "hypertension",
        "DIBEV_A": "diabetes",
        "EMPDYSMSS3_A": "days_missed_work",
        "WTFA_A": "survey_weight",
        "PSTRAT": "survey_stratum",
        "PPSU": "survey_psu"
    }

    df = df[list(mapping.keys())].rename(columns=mapping)

    df["days_missed_work"] = (df["days_missed_work"].where(df["days_missed_work"].between(0, 130)))

    df["year"] = 2025

    return clean_common_features(df)


def clean_common_features(df):
    df = df.copy()

    binary_columns = [
        "asthma_history",
        "copd",
        "hypertension",
        "diabetes"
    ]

    for column in binary_columns:
        df[column] = clean_binary(df[column])

    df["age"] = df["age"].where(df["age"].between(18, 85))
    df["sex"] = df["sex"].map({1: "Male", 2: "Female"})

    df["bmi_category"] = df["bmi_category"].map({
        1: "Underweight",
        2: "Normal",
        3: "Overweight",
        4: "Obese"
    })

    df["smoking_status"] = df["smoking_status"].map({
        1: "Current daily smoker",
        2: "Current occasional smoker",
        3: "Former smoker",
        4: "Never smoker"
    })

    return df


def combine_datasets(df_2015, df_2025):
    return pd.concat([df_2015, df_2025], ignore_index=True)

# Generate sickness absence classification targets.
def create_targets(df):
    df = df.dropna(subset=["days_missed_work"]).copy()
    df["any_absence"] = (df["days_missed_work"] > 0).astype(int)
    df["absence_6plus"] = (df["days_missed_work"] >= 6).astype(int)
    return df

def feature_association(df, feature, target):
    result = (df.groupby(feature, observed=True)[target]
                .agg(respondents="count", positive_cases="sum", positive_rate="mean"))
    result["positive_rate"] *= 100
    return result.round(2)