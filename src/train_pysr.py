import pandas as pd
import datetime as dt

from matplotlib import pyplot as plt
from pysr import PySRRegressor
from sklearn.preprocessing import StandardScaler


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
            "tan": 2,
            "exp": 2,
            "log": 2,
            "sqrt": 2,
        },
        model_selection="best",
        loss="loss(x, y) = (x - y)^2",
        equation_file=f"./src/data/experiments/sr_{timestamp}_experiments.csv",
        update=True,
        extra_sympy_mappings={
            "inv": lambda x: 1 / x,
            "sub": lambda x, y : x - y,
            "div": lambda x, y : x/y,
            "mul": lambda x, y : x*y,
            "add": lambda x, y : x + y,
            "neg": lambda x    : -x,
            "pow": lambda x, y : x**y,
            "sqrt": lambda x: x**0.5,
            "square": lambda x: x**2,
            "cube": lambda x: x**3,
        },
    )

    # * Time series data
    df = pd.read_parquet("./src/data/data_pysr.parquet")
    y_train = df[["r_400"]]
    x_train_df = df.drop("r_400", axis="columns")

    # * Scaling
    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(x_train_df)
    x_train = pd.DataFrame(data=x_train_scaled, columns=x_train_df.columns)

    y_train = scaler.fit_transform(y_train)

    model.fit(x_train, y_train)

    print(model.sympy())
    print(model.latex()[0])
    print(model)

    plt.scatter(y_train[:, 0], model(x_train)[:, 0])
    plt.xlabel("Truth")
    plt.ylabel("Prediction")
    plt.show()


if __name__ == "__main__":
    main()
