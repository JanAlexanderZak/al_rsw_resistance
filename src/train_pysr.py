from pathlib import Path

import pandas as pd
import datetime as dt

from matplotlib import pyplot as plt
from pysr import PySRRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, root_mean_squared_error, mean_absolute_error

SCRIPT_DIR = Path(__file__).parent


def main():
    timestamp = dt.datetime.now().replace(second=0, microsecond=0)
    timestamp = str(timestamp).replace(" ", "_").replace(":", "_")[:-3]

    model = PySRRegressor(
        niterations=1000,
        populations=200,
        population_size=500,
        ncyclesperiteration=500,
        maxsize=15,
        #warmup_maxsize_by=0.001,
        maxdepth=5,
        binary_operators=[
            "+",
            "-",
            "*",
            "/",
            "^",
        ],
        complexity_of_operators={"+": 3, "-": 3,},
        unary_operators=[
            "log",
            "neg",
            #"cos",
            "exp",
            #"sin",
            #"tan",
            "tanh",
            #"inv(x) = 1/x",
            "sqrt",
            "square",
            "cube",
        ],
        constraints={
            "square": 2,
            "cube": 2,
            "tanh": 2,
            "exp": 2,
            "log": 2,
            "sqrt": 2,
        },
        model_selection="best",
        loss="loss(x, y) = (x - y)^2",
        equation_file=str(SCRIPT_DIR / f"data/experiments/sr_{timestamp}_experiments.csv"),
        update=True,
        random_state=42,
        extra_sympy_mappings={
            "neg": lambda x    : -x,
            "sqrt": lambda x: x**0.5,
            "square": lambda x: x**2,
            "cube": lambda x: x**3,
        },
    )

    df = pd.read_parquet(SCRIPT_DIR / "data/data_pysr.parquet")
    y = df["r_400"]
    X = df.drop("r_400", axis="columns")

    # * Train/test split
    X_train_raw, X_test_raw, y_train_raw, y_test_raw = train_test_split(
        X, y, test_size=0.4, random_state=42,
    )

    # * Scaling
    scaler_x = StandardScaler()
    X_train_scaled = scaler_x.fit_transform(X_train_raw)
    X_test_scaled = scaler_x.transform(X_test_raw)

    X_train = pd.DataFrame(data=X_train_scaled, columns=X.columns)
    X_test = pd.DataFrame(data=X_test_scaled, columns=X.columns)

    scaler_y = StandardScaler()
    y_train = scaler_y.fit_transform(y_train_raw.values.reshape(-1, 1)).ravel()
    y_test = scaler_y.transform(y_test_raw.values.reshape(-1, 1)).ravel()

    model.fit(X_train, y_train)

    print(model.sympy())
    print(model.latex()[0])
    print(model)

    # * Evaluation on test set
    y_pred_train = model.predict(X_train)
    y_pred_test = model.predict(X_test)

    print(f"\n--- Train metrics ---")
    print(f"R²:   {r2_score(y_train, y_pred_train):.4f}")
    print(f"RMSE: {root_mean_squared_error(y_train, y_pred_train):.4f}")
    print(f"MAE:  {mean_absolute_error(y_train, y_pred_train):.4f}")

    print(f"\n--- Test metrics ---")
    print(f"R²:   {r2_score(y_test, y_pred_test):.4f}")
    print(f"RMSE: {root_mean_squared_error(y_test, y_pred_test):.4f}")
    print(f"MAE:  {mean_absolute_error(y_test, y_pred_test):.4f}")

    plt.scatter(y_test, y_pred_test)
    plt.xlabel("Truth")
    plt.ylabel("Prediction")
    plt.title("Test Set: Truth vs Prediction")
    plt.show()


if __name__ == "__main__":
    main()
