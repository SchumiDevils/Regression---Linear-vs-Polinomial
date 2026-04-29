"""Proiect: Comparatie modele de regresie (liniar vs polinomial grad 2)

Date: reale (Kaggle)
Dataset: Forest Surfaces in Romania 1990–2019 (gpreda)
Serie folosita: Category=Total, Region=TOTAL, ani 1990–2019
Unitate: Thousands hectares (mii hectare)

Rulare:
    - Python 3.x
    - Dependinte: numpy, pandas, scipy, statsmodels, scikit-learn, matplotlib
    - Optional (doar daca lipseste CSV-ul local): kagglehub
    - Instalare (pip): pip install -r requirements.txt

Fisiere folosite/generate la rulare:
    - Iachim_Cristian_forest_surfaces_ro_total_1990_2019.csv (seria filtrata, cu metadate)
    - Iachim_Cristian_date.csv (coloane: x=an, y=mii hectare)
    - grafice .png (modele, reziduuri, comparatii)

"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.stats as stats
import statsmodels.api as sm

import matplotlib

matplotlib.use("Agg")  # permite salvarea graficelor fara GUI
import matplotlib.pyplot as plt

from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score


def main() -> None:
    # --------------------
    # 1) Incarcare date (dataset real)
    # --------------------
    out_dir = Path(__file__).resolve().parent
    full_csv_path = out_dir / "Iachim_Cristian_forest_surfaces_ro_total_1990_2019.csv"
    xy_csv_path = out_dir / "Iachim_Cristian_date.csv"

    if full_csv_path.exists():
        df = pd.read_csv(full_csv_path)
    else:
        try:
            import kagglehub

            dataset_dir = Path(kagglehub.dataset_download("gpreda/forest-surfaces-evolution-in-romania-19902019"))
            raw = pd.read_csv(dataset_dir / "forest_surfaces_romania_en_1990_2019.csv")
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(
                "Nu gasesc CSV-ul local si nu pot descarca din Kaggle. "
                "Asigura-te ca exista fisierul Iachim_Cristian_forest_surfaces_ro_total_1990_2019.csv "
                "in acelasi folder cu scriptul."
            ) from exc

        df = raw[(raw["Category"].str.lower() == "total") & (raw["Region"].str.upper() == "TOTAL")].copy()
        df = df[(df["Year"] >= 1990) & (df["Year"] <= 2019)].sort_values("Year")
        df.to_csv(full_csv_path, index=False)

    df = df.sort_values("Year")
    x = df["Year"].to_numpy(dtype=float)
    y = df["Value"].to_numpy(dtype=float)
    n = int(len(x))

    # Export dataset folosit in regresie (x,y)
    pd.DataFrame({"x": x, "y": y}).to_csv(xy_csv_path, index=False)
    print(f"Salvat setul de date: {xy_csv_path.name} ({n} linii)")

    plt.rcParams.update({"figure.dpi": 120, "axes.grid": True, "grid.alpha": 0.3})

    fig_path_data = out_dir / "Iachim_Cristian_fig1_date.png"
    plt.figure(figsize=(8, 5))
    plt.scatter(
        x,
        y,
        color="steelblue",
        edgecolors="white",
        linewidths=0.5,
        s=60,
        label="Date observate",
    )
    plt.xlabel("An (x)")
    plt.ylabel("Suprafata forestiera (mii ha)")
    plt.title("Forest Surfaces Romania 1990–2019 (TOTAL)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(fig_path_data)
    plt.close()

    # --------------------
    # 2) Model liniar: y = b0 + b1*x
    # --------------------
    X_lin = sm.add_constant(x)
    model_lin = sm.OLS(y, X_lin).fit()

    b0, b1 = model_lin.params
    ci_lin = model_lin.conf_int(alpha=0.05)
    pv_lin = model_lin.pvalues
    r2_lin = float(model_lin.rsquared)
    r2adj_lin = float(model_lin.rsquared_adj)
    f_pval_lin = float(model_lin.f_pvalue)

    print("=" * 60)
    print("MODEL LINIAR")
    print(f"Ecuatie:  y_hat = {b0:.4f} + {b1:.4f} * x")
    print("Coeficienti (CI 95%, p-value):")
    print(f"  b0 = {b0:10.4f}   CI=[{ci_lin[0][0]:.4f}, {ci_lin[0][1]:.4f}]   p={pv_lin[0]:.4e}")
    print(f"  b1 = {b1:10.4f}   CI=[{ci_lin[1][0]:.4f}, {ci_lin[1][1]:.4f}]   p={pv_lin[1]:.4e}")
    print("Indicatori calitate:")
    print(f"  R^2          = {r2_lin:.6f}")
    print(f"  R^2 ajustat  = {r2adj_lin:.6f}")
    print(f"  p-value (F)  = {f_pval_lin:.4e}")

    # Curba + CI
    x_plot = np.linspace(x.min(), x.max(), 300)
    X_plot = sm.add_constant(x_plot)
    pred_lin = model_lin.get_prediction(X_plot).summary_frame(alpha=0.05)

    fig_path_lin = out_dir / "Iachim_Cristian_fig2_liniar_ci.png"
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.scatter(
        x,
        y,
        color="steelblue",
        edgecolors="white",
        linewidths=0.5,
        s=60,
        label="Date observate",
        zorder=5,
    )
    ax.plot(x_plot, pred_lin["mean"], "r-", linewidth=2, label="Curba regresie")
    ax.fill_between(
        x_plot,
        pred_lin["mean_ci_lower"],
        pred_lin["mean_ci_upper"],
        alpha=0.35,
        color="orange",
        label="CI medie 95%",
    )
    ax.fill_between(
        x_plot,
        pred_lin["obs_ci_lower"],
        pred_lin["obs_ci_upper"],
        alpha=0.15,
        color="red",
        label="CI previziune 95%",
    )
    ax.set_xlabel("An (x)")
    ax.set_ylabel("Suprafata forestiera (mii ha)")
    ax.set_title("Model liniar: regresie + intervale")
    ax.legend()
    fig.tight_layout()
    fig.savefig(fig_path_lin)
    plt.close(fig)

    # Reziduuri
    resid_lin = model_lin.resid
    sigma_resid_lin = math.sqrt(float(model_lin.mse_resid))
    ci_resid = 2 * sigma_resid_lin

    fig_path_lin_res = out_dir / "Iachim_Cristian_fig3_liniar_reziduuri.png"
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.scatter(
        x,
        resid_lin,
        color="steelblue",
        edgecolors="white",
        linewidths=0.5,
        s=60,
        zorder=5,
        label="Reziduuri",
    )
    ax.axhline(0, color="red", linewidth=1.5, linestyle="--", label="Zero")
    ax.axhline(ci_resid, color="orange", linewidth=1.2, linestyle=":", label=f"±2σ (σ={sigma_resid_lin:.2f})")
    ax.axhline(-ci_resid, color="orange", linewidth=1.2, linestyle=":")
    ax.set_xlabel("An (x)")
    ax.set_ylabel("Reziduuri")
    ax.set_title("Model liniar: reziduuri")
    ax.legend()
    fig.tight_layout()
    fig.savefig(fig_path_lin_res)
    plt.close(fig)

    print(f"Reziduuri (liniar): medie={float(np.mean(resid_lin)):.4f}, std={float(np.std(resid_lin, ddof=1)):.4f}")
    print(f"Observatii in afara ±2σ: {int(np.sum(np.abs(resid_lin) > ci_resid))}")

    # Previziune punctuala + CI previziune (an existent in dataset)
    x_new = 2019.0
    X_new_lin = np.array([[1.0, x_new]])
    pred_new_lin = model_lin.get_prediction(X_new_lin).summary_frame(alpha=0.05)
    y_hat_lin_new = float(pred_new_lin["mean"].values[0])
    y_real_new = float(df.loc[df["Year"] == int(x_new), "Value"].iloc[0])

    print("Previziune (liniar):")
    print(f"  x_new (an) = {int(x_new)}")
    print(f"  y_hat = {y_hat_lin_new:.4f}")
    print(f"  Valoare observata (dataset) = {y_real_new:.4f}")
    print(
        "  CI previziune 95%: "
        f"[{float(pred_new_lin['obs_ci_lower'].values[0]):.4f}, {float(pred_new_lin['obs_ci_upper'].values[0]):.4f}]"
    )

    # --------------------
    # 3) Model polinomial grad 2: y = a0 + a1*x + a2*x^2
    # --------------------
    poly_feat = PolynomialFeatures(degree=2, include_bias=True)
    X_poly = poly_feat.fit_transform(x.reshape(-1, 1))

    model_poly = LinearRegression(fit_intercept=False)
    model_poly.fit(X_poly, y)

    a0, a1, a2 = model_poly.coef_
    y_hat_poly = model_poly.predict(X_poly)
    resid_poly = y - y_hat_poly

    r2_poly = float(r2_score(y, y_hat_poly))
    p_pred = 2  # predictori: x si x^2
    r2adj_poly = float(1 - (1 - r2_poly) * (n - 1) / (n - p_pred - 1))

    ss_res = float(np.sum(resid_poly**2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    # F-statistic (pe baza lui R^2)
    F_poly = float((r2_poly / p_pred) / ((1 - r2_poly) / (n - p_pred - 1)))
    f_pval_poly = float(1 - stats.f.cdf(F_poly, p_pred, n - p_pred - 1))

    print("=" * 60)
    print("MODEL POLINOMIAL (grad 2)")
    print(f"Ecuatie:  y_hat = {a0:.4f} + {a1:.4f}*x + {a2:.4f}*x^2")
    print("Indicatori calitate:")
    print(f"  R^2          = {r2_poly:.6f}")
    print(f"  R^2 ajustat  = {r2adj_poly:.6f}")
    print(f"  F-statistic  = {F_poly:.4f}")
    print(f"  p-value (F)  = {f_pval_poly:.4e}")

    # Curba polinomiala
    x_plot2 = np.linspace(x.min(), x.max(), 300)
    X_plot2 = poly_feat.transform(x_plot2.reshape(-1, 1))
    y_plot_poly = model_poly.predict(X_plot2)

    fig_path_poly = out_dir / "Iachim_Cristian_fig4_polinomial.png"
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.scatter(
        x,
        y,
        color="steelblue",
        edgecolors="white",
        linewidths=0.5,
        s=60,
        label="Date observate",
        zorder=5,
    )
    ax.plot(x_plot2, y_plot_poly, "g-", linewidth=2, label="Curba regresie (grad 2)")
    ax.set_xlabel("An (x)")
    ax.set_ylabel("Suprafata forestiera (mii ha)")
    ax.set_title("Model polinomial: regresie")
    ax.legend()
    fig.tight_layout()
    fig.savefig(fig_path_poly)
    plt.close(fig)

    # Reziduuri polinomial
    sigma_resid_poly = math.sqrt(ss_res / (n - p_pred - 1))

    fig_path_poly_res = out_dir / "Iachim_Cristian_fig5_polinomial_reziduuri.png"
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.scatter(
        x,
        resid_poly,
        color="seagreen",
        edgecolors="white",
        linewidths=0.5,
        s=60,
        zorder=5,
        label="Reziduuri",
    )
    ax.axhline(0, color="red", linewidth=1.5, linestyle="--", label="Zero")
    ax.axhline(2 * sigma_resid_poly, color="orange", linewidth=1.2, linestyle=":", label=f"±2σ (σ={sigma_resid_poly:.2f})")
    ax.axhline(-2 * sigma_resid_poly, color="orange", linewidth=1.2, linestyle=":")
    ax.set_xlabel("An (x)")
    ax.set_ylabel("Reziduuri")
    ax.set_title("Model polinomial: reziduuri")
    ax.legend()
    fig.tight_layout()
    fig.savefig(fig_path_poly_res)
    plt.close(fig)

    print(f"Reziduuri (polinomial): medie={float(np.mean(resid_poly)):.4f}, std={float(np.std(resid_poly, ddof=1)):.4f}")
    print(f"Observatii in afara ±2σ: {int(np.sum(np.abs(resid_poly) > 2 * sigma_resid_poly))}")

    # Previziune polinomiala
    X_new_poly = poly_feat.transform(np.array([[x_new]]))
    y_hat_poly_new = float(model_poly.predict(X_new_poly)[0])

    print("Previziune (polinomial):")
    print(f"  x_new (an) = {int(x_new)}")
    print(f"  y_hat = {y_hat_poly_new:.4f}")
    print(f"  Valoare observata (dataset) = {y_real_new:.4f}")
    print(f"  Eroare previziune liniar    = {abs(y_hat_lin_new - y_real_new):.4f}")
    print(f"  Eroare previziune polinomial = {abs(y_hat_poly_new - y_real_new):.4f}")

    # --------------------
    # 4) Analiza comparativa + grafice
    # --------------------
    print("=" * 70)
    print(f"{'INDICATOR':<30} {'LINIAR':>15} {'POLINOMIAL':>15}")
    print("-" * 70)
    print(f"{'R^2':<30} {r2_lin:>15.6f} {r2_poly:>15.6f}")
    print(f"{'R^2 ajustat':<30} {r2adj_lin:>15.6f} {r2adj_poly:>15.6f}")
    print(f"{'p-value F':<30} {f_pval_lin:>15.4e} {f_pval_poly:>15.4e}")
    print(f"{'Eroare previziune x=2019':<30} {abs(y_hat_lin_new - y_real_new):>15.4f} {abs(y_hat_poly_new - y_real_new):>15.4f}")
    print(f"{'Std reziduuri':<30} {sigma_resid_lin:>15.4f} {sigma_resid_poly:>15.4f}")
    print("=" * 70)

    delta_r2adj = r2adj_poly - r2adj_lin
    model_ales = "POLINOMIAL" if delta_r2adj > 0.01 else "LINIAR"

    err_lin = abs(y_hat_lin_new - y_real_new)
    err_poly = abs(y_hat_poly_new - y_real_new)

    print("\nCONCLUZIE:")
    print(f"  Diferenta R^2 ajustat (poly - lin) = {delta_r2adj:.6f}")
    if model_ales == "POLINOMIAL":
        print("  Model ales: MODEL POLINOMIAL (grad 2)")
        print(
            f"  La x_new={x_new}: eroare liniar={err_lin:.4f}, eroare polinomial={err_poly:.4f}"
        )
        if err_poly < err_lin:
            print("  Argumente: R^2 ajustat superior + eroare de previziune mai mica (consistent cu relatia reala patrata)")
        else:
            print("  Argumente: R^2 ajustat superior (modelul explica mai bine relatia globala; la x_new eroarea poate fi mai mare)")
    else:
        print("  Model ales: MODEL LINIAR")

    # Comparatie reziduuri
    fig_path_res_cmp = out_dir / "Iachim_Cristian_fig6_comparatie_reziduuri.png"
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)
    for ax, resid, title, color in [
        (axes[0], resid_lin, "Reziduuri – Model liniar", "steelblue"),
        (axes[1], resid_poly, "Reziduuri – Model polinomial", "seagreen"),
    ]:
        ax.scatter(x, resid, color=color, edgecolors="white", linewidths=0.5, s=55, zorder=5)
        ax.axhline(0, color="red", linewidth=1.5, linestyle="--")
        ax.set_xlabel("An (x)")
        ax.set_ylabel("Reziduuri")
        ax.set_title(title)

    fig.suptitle("Comparatie reziduuri: liniar vs polinomial", fontweight="bold")
    fig.tight_layout()
    fig.savefig(fig_path_res_cmp)
    plt.close(fig)

    # Comparatie curbe
    fig_path_curve_cmp = out_dir / "Iachim_Cristian_fig7_comparatie_curbe.png"
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.scatter(
        x,
        y,
        color="steelblue",
        edgecolors="white",
        linewidths=0.5,
        s=60,
        label="Date observate",
        zorder=5,
    )
    ax.plot(x_plot, pred_lin["mean"], "r-", linewidth=2, label="Regresie liniara")
    ax.plot(x_plot2, y_plot_poly, "g-", linewidth=2, label="Regresie polinomiala (grad 2)")
    ax.axvline(x_new, color="gray", linestyle=":", linewidth=1.2)
    ax.scatter([x_new], [y_hat_lin_new], color="red", s=120, zorder=6, marker="^")
    ax.scatter([x_new], [y_hat_poly_new], color="seagreen", s=120, zorder=6, marker="^")
    ax.set_xlabel("An (x)")
    ax.set_ylabel("Suprafata forestiera (mii ha)")
    ax.set_title("Comparatie: curbe de regresie")
    ax.legend()
    fig.tight_layout()
    fig.savefig(fig_path_curve_cmp)
    plt.close(fig)

    print("\nFisiere grafice salvate:")
    for p in [
        fig_path_data,
        fig_path_lin,
        fig_path_lin_res,
        fig_path_poly,
        fig_path_poly_res,
        fig_path_res_cmp,
        fig_path_curve_cmp,
    ]:
        print(f"  - {p.name}")


if __name__ == "__main__":
    main()
