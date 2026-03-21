from pathlib import Path

import pandas as pd
import shap

from matplotlib import pyplot as plt
from xgboost import XGBRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, root_mean_squared_error, mean_absolute_error

SCRIPT_DIR = Path(__file__).parent
PLOTS_DIR = SCRIPT_DIR / "plots"
YLIM = (-4.0, 4.0)
EFFECT_YLABEL = r"Effect on resistance, $\bf{r}$ $(t=400) \ [\mu \Omega]$"
RHO_E_LABEL = r"Spec. electr. resistance, $[\Omega$m]"


def prepare_data(path: Path = SCRIPT_DIR / "data/data_xgboost.parquet") -> pd.DataFrame:
    df = pd.read_parquet(path)

    df_mean = df.groupby(
        by=[
            "force_max",
            "sheets_thk",
            "alloy_type",
            "supplier_type",
            "sheet_1_mat_id",
            "sheet_2_mat_id",
            "cap_thk",
            "rho_e",
        ],
    ).mean().reset_index()

    return df_mean


def save_shap_dependence_plot(
    feature: str,
    shap_values,
    x_data: pd.DataFrame,
    xlabel: str,
    interaction_index: str,
    colorbar_label: str,
    filename: str,
    x_jitter: float = 0.2,
):
    shap.dependence_plot(
        feature,
        shap_values,
        x_data,
        interaction_index=interaction_index,
        show=False, alpha=0.4, x_jitter=x_jitter,
    )
    fig, ax = plt.gcf(), plt.gca()
    ax.set_ylim(*YLIM)
    ax.set_ylabel(EFFECT_YLABEL)
    ax.set_xlabel(xlabel)
    fig.axes[-1].set_ylabel(colorbar_label)
    plt.savefig(PLOTS_DIR / filename, dpi=300)
    plt.close()


def main():
    df_mean = prepare_data()

    y = df_mean["r_p400"]
    X = df_mean.drop("r_p400", axis="columns")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42,
    )

    xgb = XGBRegressor(
        n_estimators=13,
        max_depth=5,
        reg_alpha=0.1,
        reg_lambda=1,
        gamma=0,
        max_bin=200,
        random_state=42,
    )
    xgb.fit(X_train, y_train)

    y_pred_test = xgb.predict(X_test)

    print(f"--- Test metrics ---")
    print(f"R²:   {r2_score(y_test, y_pred_test):.4f}")
    print(f"RMSE: {root_mean_squared_error(y_test, y_pred_test):.4f}")
    print(f"MAE:  {mean_absolute_error(y_test, y_pred_test):.4f}")

    explainer = shap.TreeExplainer(xgb)
    shap_values = explainer.shap_values(X_test)

    plots = [
        ("sheets_thk", "Combined thk. [mm]", "rho_e", RHO_E_LABEL, "dependence_plot_sheets_thk.png", 1.0),
        ("force_max", "Max. force [kN]", "rho_e", RHO_E_LABEL, "dependence_plot_force_max.png", 0.2),
        ("rho_e", RHO_E_LABEL, "sheets_thk", "Combined thk. [mm]", "dependence_plot_rho_e.png", 0.2),
        ("supplier_type", "Supplier type [-]", "rho_e", RHO_E_LABEL, "dependence_plot_supplier_type.png", 0.2),
        ("cap_thk", "Cap thickness [mm]", "rho_e", RHO_E_LABEL, "dependence_plot_cap_thk.png", 0.2),
    ]

    for feature, xlabel, interaction, colorbar_label, filename, jitter in plots:
        save_shap_dependence_plot(
            feature, shap_values, X_test,
            xlabel=xlabel,
            interaction_index=interaction,
            colorbar_label=colorbar_label,
            filename=filename,
            x_jitter=jitter,
        )


if __name__ == "__main__":
    main()
