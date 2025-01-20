import pandas as pd
import shap

from matplotlib import pyplot as plt
from xgboost import XGBRegressor
from sklearn.model_selection import train_test_split


def prepare_data(path: str = "./src/data/data_xgboost.parquet") -> pd.DataFrame:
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
        ],
    ).mean().reset_index()

    return df_mean


def main():
    df_mean = prepare_data()

    y_train = df_mean[["r_p400"]]
    x_train_df = df_mean.drop("r_p400", axis="columns")

    x_train, x_test, y_train, y_test = train_test_split(
        x_train_df, y_train, train_size=0.6, test_size=0.4,
    )

    xgb = XGBRegressor(
        n_estimators=13,
        max_depth=5,
    )
    xgb.fit(x_train, y_train)
    y_pred_xgb = xgb.predict(x_test) 
    y_test["pred"] = y_pred_xgb

    x_test_shap = x_test
    explainer = shap.TreeExplainer(xgb)
    shap_values = explainer.shap_values(x_test_shap)

    shap.dependence_plot(
        "sheets_thk",
        shap_values,
        x_test_shap,
        interaction_index="rho_e",
        show=False, alpha=0.4, x_jitter=1,
    )
    fig, ax = plt.gcf(), plt.gca()
    ax.set_ylim(-4.0, 4.0)
    ax.set_ylabel(r"Effect on resistance, $\bf{r}$ $(t=400) \ [\mu \Omega]$")
    ax.set_xlabel("Combined thk. [mm]")
    fig.axes[-1].set_ylabel(r"Spec. electr. resistance, $[\Omega$m]")
    plt.savefig(f'src/plots/dependence_plot_sheets_thk.png', dpi=300)

    shap.dependence_plot(
        "force_max",
        shap_values,
        x_test_shap,
        interaction_index="rho_e",
        show=False, alpha=0.4, x_jitter=0.2,
    )
    fig, ax = plt.gcf(), plt.gca()
    ax.set_ylim(-4.0, 4.0)
    ax.set_ylabel(r"Effect on resistance, $\bf{r}$ $(t=400) \ [\mu \Omega]$")
    ax.set_xlabel("Max. force [kN]")
    fig.axes[-1].set_ylabel(r"Spec. electr. resistance, $[\Omega$m]")
    plt.savefig(f'src/plots/dependence_plot_force_max.png', dpi=300)

    shap.dependence_plot(
        "rho_e",
        shap_values,
        x_test_shap,
        interaction_index="sheets_thk",
        show=False, alpha=0.4, x_jitter=0.2,
    )
    fig, ax = plt.gcf(), plt.gca()
    ax.set_ylabel(r"Effect on resistance, $\bf{r}$ $(t=400) \ [\mu \Omega]$")
    ax.set_xlabel(r"Spec. electr. resistance, $[\Omega$m]")
    ax.set_ylim(-4.0, 4.0)
    fig.axes[-1].set_ylabel('Combined thk. [mm]')
    plt.savefig(f'src/plots/dependence_plot_rho_e.png', dpi=300)

    shap.dependence_plot(
        "supplier_type",
        shap_values,
        x_test_shap,
        interaction_index="rho_e",
        show=False, alpha=0.4, x_jitter=0.2,
    )
    fig, ax = plt.gcf(), plt.gca()
    ax.set_ylabel(r"Effect on resistance, $\bf{r}$ $(t=400) \ [\mu \Omega]$")
    ax.set_xlabel("Supplier type [-]")
    ax.set_ylim(-4.0, 4.0)
    fig.axes[-1].set_ylabel(r"Spec. electr. resistance, $[\Omega$m]")
    plt.savefig(f'src/plots/dependence_plot_supplier_type.png', dpi=300)

    shap.dependence_plot(
        "cap_thk",
        shap_values,
        x_test_shap,
        interaction_index="rho_e",
        show=False, alpha=0.4, x_jitter=0.2,
    )
    fig, ax = plt.gcf(), plt.gca()
    ax.set_ylabel(r"Effect on resistance, $\bf{r}$ $(t=400) \ [\mu \Omega]$")
    ax.set_xlabel(r"Cap thickness [mm]")
    ax.set_ylim(-4.0, 4.0)
    fig.axes[-1].set_ylabel(r"Spec. electr. resistance, $[\Omega$m]")
    plt.savefig(f'src/plots/dependence_plot_cap_thk.png', dpi=300)


if __name__ == "__main__":
    main()
