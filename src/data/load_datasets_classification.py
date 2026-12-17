from pathlib import Path
import numpy as np
import pandas as pd


# ==================================================
# DIRETÓRIO DOS DATASETS
# ==================================================

DATA_DIR = (
    Path(__file__).resolve().parents[2]
    / "datasets"
    / "classification_dataset"
)


# ==================================================
# LOCALIZAÇÃO DOS ARQUIVOS
# ==================================================

def get_file(*relative_path):

    path = DATA_DIR.joinpath(*relative_path)

    if not path.is_file():
        raise FileNotFoundError(
            f"Arquivo não encontrado: {path}"
        )

    return path


# ==================================================
# SEPARAÇÃO DOS ATRIBUTOS E CLASSES
# ==================================================

def split_features_target(df):

    """
    Separa X e y.

    X:
        Atributos de entrada.

    y:
        Classes codificadas em inteiros.

    class_names:
        Nomes originais das classes.

    O Label Encoding é feito com NumPy,
    sem utilizar ferramentas adicionais do sklearn.
    """

    df = df.dropna(
        subset=["class"]
    ).copy()

    X = df.drop(
        columns="class"
    ).copy()

    X = X.apply(
        pd.to_numeric,
        errors="raise"
    )

    classes, y = np.unique(
        df["class"].to_numpy(),
        return_inverse=True
    )

    if X.isna().any().any():

        missing = X.columns[
            X.isna().any()
        ].tolist()

        raise ValueError(
            f"Atributos com valores ausentes: {missing}"
        )

    if not np.isfinite(X.to_numpy(dtype=float)).all():

        raise ValueError(
            "Existem valores infinitos nos atributos."
        )

    return (
        X,
        y.astype(int),
        classes.tolist()
    )


# ==================================================
# 1. IRIS
# ==================================================

def load_iris():

    """
    Iris Dataset.

    150 amostras.
    4 atributos.
    3 classes.
    """

    path = get_file("iris", "bezdekIris.data")

    columns = [
        "sepal_length",
        "sepal_width",
        "petal_length",
        "petal_width",
        "class"
    ]

    df = pd.read_csv(
        path,
        header=None,
        names=columns
    )

    return split_features_target(df)


# ==================================================
# 2. VERTEBRAL COLUMN
# ==================================================

def load_vertebral_column():
    """
    Vertebral Column Dataset - 3 classes.

    310 amostras.
    6 atributos.
    3 classes:
        DH: Disk Hernia
        SL: Spondylolisthesis
        NO: Normal
    """

    path = get_file("vertebral+column", "column_3C.dat")

    columns = [
        "pelvic_incidence",
        "pelvic_tilt",
        "lumbar_lordosis_angle",
        "sacral_slope",
        "pelvic_radius",
        "spondylolisthesis_grade",
        "class"
    ]

    df = pd.read_csv(
        path,
        sep=r"\s+",
        header=None,
        names=columns
    )

    return split_features_target(df)


# ==================================================
# 3. BREAST CANCER ORIGINAL
# ==================================================

def load_breast_cancer():
    """
    Breast Cancer Wisconsin - Original.

    699 amostras originais.
    9 atributos.
    2 classes.

    Remove:
        - ID.
        - 16 amostras com Bare Nuclei ausente.

    Resultado esperado:
        683 amostras.
        9 atributos.
    """

    path = get_file(
        "breast+cancer+wisconsin+original",
        "breast-cancer-wisconsin.data"
    )

    columns = [
        "id",
        "clump_thickness",
        "cell_size",
        "cell_shape",
        "adhesion",
        "epithelial_size",
        "bare_nuclei",
        "bland_chromatin",
        "normal_nucleoli",
        "mitoses",
        "class"
    ]

    df = pd.read_csv(
        path,
        header=None,
        names=columns,
        na_values="?"
    )

    df = df.drop(
        columns="id"
    )

    df["bare_nuclei"] = pd.to_numeric(
        df["bare_nuclei"],
        errors="coerce"
    )

    missing_count = df["bare_nuclei"].isna().sum()

    if missing_count != 16:
        raise ValueError(
            f"Esperadas 16 amostras ausentes em Bare Nuclei, "
            f"encontradas {missing_count}."
        )

    df = df.dropna(
        subset=["bare_nuclei"]
    ).copy()

    df["class"] = pd.to_numeric(
        df["class"],
        errors="raise"
    ).map({
        2: "benign",
        4: "malignant"
    })

    return split_features_target(df)


# ==================================================
# 4. DERMATOLOGY
# ==================================================

def load_dermatology():
    """
    Dermatology Dataset.

    366 amostras.
    34 atributos.
    6 classes.

    Os 8 valores ausentes de idade são
    substituídos pela mediana.
    """

    path = get_file("dermatology", "dermatology.data")

    columns = (
        [f"attribute_{i}" for i in range(1, 34)]
        + ["age", "class"]
    )

    df = pd.read_csv(
        path,
        header=None,
        names=columns,
        na_values="?"
    )

    df["age"] = pd.to_numeric(
        df["age"],
        errors="coerce"
    )

    median_age = df["age"].median()

    df["age"] = df["age"].fillna(
        median_age
    )

    return split_features_target(df)


# ==================================================
# 5. ARTIFICIAL I
# ==================================================

def load_artificial_1(seed=42):
    """
    Artificial I - problema lógico AND com ruído.

    40 amostras.
    2 atributos.
    2 classes:
        Classe 0: 30 amostras.
        Classe 1: 10 amostras.

    Quatro agrupamentos gaussianos:
        (0, 0)
        (0, 1)
        (1, 0)
        (1, 1)

    Desvio padrão: 0.1.

    Os três primeiros agrupamentos pertencem
    à classe 0. O último pertence à classe 1.
    """

    rng = np.random.default_rng(seed)

    centers = [
        (0, 0),
        (0, 1),
        (1, 0),
        (1, 1)
    ]

    points = np.vstack([
        rng.normal(
            loc=center,
            scale=0.1,
            size=(10, 2)
        )
        for center in centers
    ])

    df = pd.DataFrame(
        points,
        columns=["x1", "x2"]
    )

    df["class"] = (
        [0] * 30
        + [1] * 10
    )

    return split_features_target(df)


# ==================================================
# REGISTRO DOS DATASETS
# ==================================================

CLASSIFICATION_DATASETS = {

    "iris": load_iris,

    "vertebral_column": load_vertebral_column,

    "breast_cancer": load_breast_cancer,

    "dermatology": load_dermatology,

    "artificial_1": load_artificial_1,

}