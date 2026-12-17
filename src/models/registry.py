from .elm import ELMClassifier, ELM_PARAM_GRID
from .lvq import LVQClassifier, LVQ_PARAM_GRID
from .mlp import MLPClassifier, MLP_PARAM_GRID
from .rbf import RBFClassifier, RBF_PARAM_GRID, RBF_ARTIFICIAL_PARAM_GRID
from .som import SOMClassifier, SOM_PARAM_GRID


CLASSIFIERS = {
    "MLP": (MLPClassifier, MLP_PARAM_GRID),
    "RBF": (RBFClassifier, RBF_PARAM_GRID),
    "ELM": (ELMClassifier, ELM_PARAM_GRID),
    "LVQ": (LVQClassifier, LVQ_PARAM_GRID),
    "SOM": (SOMClassifier, SOM_PARAM_GRID),
}

CLASSIFIERS_ARTIFICIAL = {
    **CLASSIFIERS,
    "RBF": (
        RBFClassifier,
        {
            "n_centers": [5, 10, 20],
            "width_factor": [0.5, 1.0, 2.0]
        }
    )
}