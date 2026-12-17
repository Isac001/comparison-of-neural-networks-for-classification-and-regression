from pathlib import Path
import numpy as np
import pandas as pd


# ==================================================
# DIRETÓRIO DOS DATASETS
# ==================================================

DATA_DIR = (
    Path(__file__).resolve().parents[2]
    / "datasets"
    / "regression_dataset"
)


# ==================================================
# FUNÇÃO AUXILIAR
# ==================================================

def split_features_target(df, target):
    """
    Separa os atributos X da variável de saída y.

    X: DataFrame com os atributos.
    y: vetor NumPy com a variável de saída.
    """

    X = df.drop(columns=target).copy()

    y = pd.to_numeric(
        df[target],
        errors="raise"
    ).to_numpy(dtype=float)

    if not np.isfinite(y).all():
        raise ValueError(
            f"A variável de saída '{target}' "
            "possui valores ausentes ou infinitos."
        )

    return X, y


# ==================================================
# 1. ABALONE
# ==================================================

def load_abalone():
    """
    Abalone Dataset.

    4177 amostras.
    8 atributos originais, incluindo sexo.
    1 variável de saída: rings.

    Após One-Hot Encoding:
    10 atributos de entrada.
    """

    columns = [
        "sex",
        "length",
        "diameter",
        "height",
        "whole_weight",
        "shucked_weight",
        "viscera_weight",
        "shell_weight",
        "rings"
    ]

    df = pd.read_csv(
        DATA_DIR / "abalone" / "abalone.data",
        header=None,
        names=columns
    )

    df["sex"] = df["sex"].astype("category")

    return split_features_target(
        df,
        "rings"
    )


# ==================================================
# 2. AIRFOIL SELF-NOISE
# ==================================================

def load_airfoil():
    """
    Airfoil Self-Noise Dataset.

    1503 amostras.
    5 atributos de entrada.
    1 variável de saída: sound_pressure.
    """

    columns = [
        "frequency",
        "attack_angle",
        "chord_length",
        "velocity",
        "displacement_thickness",
        "sound_pressure"
    ]

    df = pd.read_csv(
        DATA_DIR
        / "airfoil+self+noise"
        / "airfoil_self_noise.dat",
        sep=r"\s+",
        header=None,
        names=columns
    )

    return split_features_target(
        df,
        "sound_pressure"
    )


# ==================================================
# 3. BOSTON HOUSING
# ==================================================

def load_boston_housing():
    """
    Boston Housing Dataset.

    506 amostras.
    13 atributos de entrada.
    1 variável de saída: MEDV.
    """

    columns = [
        "CRIM",
        "ZN",
        "INDUS",
        "CHAS",
        "NOX",
        "RM",
        "AGE",
        "DIS",
        "RAD",
        "TAX",
        "PTRATIO",
        "B",
        "LSTAT",
        "MEDV"
    ]

    df = pd.read_csv(
        DATA_DIR / "archive" / "housing.csv",
        sep=r"\s+",
        header=None,
        names=columns
    )

    return split_features_target(
        df,
        "MEDV"
    )


# ==================================================
# 4. BIKE SHARING
# ==================================================

def load_bike_sharing():
    """
    Bike Sharing Dataset - versão diária.

    731 amostras.
    11 atributos de entrada.
    1 variável de saída: cnt.

    Remove:
    - instant
    - dteday
    - casual
    - registered
    """

    df = pd.read_csv(
        DATA_DIR
        / "bike+sharing+dataset"
        / "day.csv"
    )

    df = df.drop(
        columns=[
            "instant",
            "dteday",
            "casual",
            "registered"
        ]
    )

    return split_features_target(
        df,
        "cnt"
    )


# ==================================================
# REGISTRO DOS DATASETS
# ==================================================

REGRESSION_DATASETS = {

    "bike_sharing": load_bike_sharing,

    "abalone": load_abalone,

    "airfoil": load_airfoil,

    "boston_housing": load_boston_housing,

}