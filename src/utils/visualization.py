"""Figures for classification and regression."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.metrics import ConfusionMatrixDisplay


# ==================================================
# CLASSIFICAÇÃO
# ==================================================

def plot_confusion_matrices(matrices, class_names, title, path):

    fig, axes = plt.subplots(
        2, 3,
        figsize=(15, 9)
    )

    for ax, (model, matrix) in zip(axes.flat, matrices.items()):

        ConfusionMatrixDisplay(
            matrix,
            display_labels=class_names
        ).plot(
            ax=ax,
            cmap="Blues",
            colorbar=False,
            xticks_rotation=45
        )

        ax.set_title(model)
        ax.set_xlabel("Predito")
        ax.set_ylabel("Real")

    axes.flat[-1].axis("off")

    fig.suptitle(title)
    fig.tight_layout()

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    fig.savefig(
        path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()
    plt.close(fig)


def plot_decision_surfaces(
    models,
    X_train,
    X_test,
    y_train,
    y_test,
    class_names,
    title,
    path
):

    x_name, y_name = X_train.columns

    both = pd.concat(
        [X_train, X_test]
    )

    axis = []

    for col in (x_name, y_name):

        margin = 0.05 * (
            both[col].max() - both[col].min()
        )

        axis.append(
            np.linspace(
                both[col].min() - margin,
                both[col].max() + margin,
                200
            )
        )

    xx, yy = np.meshgrid(*axis)

    mesh = pd.DataFrame({
        x_name: xx.ravel(),
        y_name: yy.ravel()
    })

    n = len(class_names)

    colors = plt.cm.tab10(
        np.arange(n)
    )

    levels = np.arange(n + 1) - 0.5

    fig, axes = plt.subplots(
        2, 3,
        figsize=(15, 9)
    )

    for ax, (name, model) in zip(axes.flat, models.items()):

        zz = model.predict(mesh).reshape(xx.shape)

        ax.contourf(
            xx,
            yy,
            zz,
            levels=levels,
            colors=colors,
            alpha=0.25
        )

        for c, label in enumerate(class_names):

            tr = X_train[y_train == c]
            te = X_test[y_test == c]

            ax.scatter(
                tr[x_name],
                tr[y_name],
                color=colors[c],
                marker="o",
                s=18,
                label=f"{label} (treino)"
            )

            ax.scatter(
                te[x_name],
                te[y_name],
                color=colors[c],
                marker="X",
                s=60,
                edgecolors="black",
                label=f"{label} (teste)"
            )

        ax.set_title(name)
        ax.set_xlabel(x_name)
        ax.set_ylabel(y_name)

    axes.flat[-1].axis("off")

    axes.flat[-1].legend(
        *axes.flat[0].get_legend_handles_labels(),
        loc="center"
    )

    fig.suptitle(title)
    fig.tight_layout()

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    fig.savefig(
        path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()
    plt.close(fig)


# ==================================================
# REGRESSÃO
# ==================================================

def plot_regression_surfaces(
    models_data,
    dataset_name,
    target_name,
    save_path,
    grid_size=60
):

    model_names = list(models_data.keys())

    n_models = len(model_names)

    if n_models == 0:
        raise ValueError(
            "Nenhum modelo foi fornecido para a plotagem."
        )

    fig = plt.figure(
        figsize=(16, 5.5 * n_models)
    )

    for i, model_name in enumerate(model_names):

        data = models_data[model_name]

        model = data["model"]

        X_train = data["X_train"]
        X_test = data["X_test"]

        y_train = np.asarray(
            data["y_train"]
        ).ravel()

        y_test = np.asarray(
            data["y_test"]
        ).ravel()

        y_pred = np.asarray(
            data["y_pred"]
        ).ravel()

        feature_x, feature_y = data["pair"]

        realization = data["realization"]

        if feature_x not in X_train.columns:
            raise ValueError(
                f"Atributo {feature_x} não encontrado."
            )

        if feature_y not in X_train.columns:
            raise ValueError(
                f"Atributo {feature_y} não encontrado."
            )

        if len(y_test) != len(y_pred):
            raise ValueError(
                f"Quantidade de previsões diferente do teste: "
                f"{dataset_name} - {model_name}"
            )

        x_values = np.linspace(
            X_train[feature_x].min(),
            X_train[feature_x].max(),
            grid_size
        )

        y_values = np.linspace(
            X_train[feature_y].min(),
            X_train[feature_y].max(),
            grid_size
        )

        xx, yy = np.meshgrid(
            x_values,
            y_values
        )

        base_row = X_train.iloc[[0]].copy()

        for column in X_train.columns:

            if pd.api.types.is_numeric_dtype(
                X_train[column]
            ):

                base_row[column] = X_train[column].mean()

            else:

                mode = X_train[column].mode(
                    dropna=True
                )

                if mode.empty:
                    raise ValueError(
                        f"Não foi possível determinar a moda "
                        f"do atributo {column}."
                    )

                base_row[column] = mode.iloc[0]

        X_grid = pd.concat(
            [base_row] * (grid_size ** 2),
            ignore_index=True
        )

        X_grid[feature_x] = xx.ravel()
        X_grid[feature_y] = yy.ravel()

        Z = model.predict(X_grid)

        Z = np.asarray(Z).reshape(xx.shape)

        ax1 = fig.add_subplot(
            n_models,
            2,
            2 * i + 1,
            projection="3d"
        )

        ax1.plot_surface(
            xx,
            yy,
            Z,
            cmap="viridis",
            alpha=0.6,
            linewidth=0
        )

        ax1.scatter(
            X_train[feature_x],
            X_train[feature_y],
            y_train,
            s=8,
            marker="o",
            color="tab:blue",
            label="Treino"
        )

        ax1.scatter(
            X_test[feature_x],
            X_test[feature_y],
            y_test,
            s=18,
            marker="^",
            color="tab:red",
            label="Teste"
        )

        ax1.set_xlabel(feature_x)
        ax1.set_ylabel(feature_y)
        ax1.set_zlabel(target_name)

        ax1.set_title(
            f"{model_name} - Superfície de regressão\n"
            f"Realização {realization}"
        )

        ax1.view_init(
            elev=22,
            azim=-60
        )

        ax1.legend()

        ax2 = fig.add_subplot(
            n_models,
            2,
            2 * i + 2
        )

        ax2.scatter(
            y_test,
            y_pred,
            alpha=0.75
        )

        minimum = min(
            y_test.min(),
            y_pred.min()
        )

        maximum = max(
            y_test.max(),
            y_pred.max()
        )

        ax2.plot(
            [minimum, maximum],
            [minimum, maximum],
            color="black",
            linestyle="--",
            label="Previsão perfeita"
        )

        ax2.set_xlabel("Valor real")
        ax2.set_ylabel("Valor previsto")

        ax2.set_title(
            f"{model_name} - Real vs. Previsto"
        )

        ax2.legend()
        ax2.grid(
            True,
            alpha=0.3
        )

    fig.suptitle(
        f"{dataset_name} - Superfícies de regressão",
        fontsize=16
    )

    fig.tight_layout(
        rect=[0, 0, 1, 0.97]
    )

    save_path = Path(save_path)

    save_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    fig.savefig(
        save_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()
    plt.close(fig)
