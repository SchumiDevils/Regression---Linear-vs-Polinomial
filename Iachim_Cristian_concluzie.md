# Proiect: Comparație modele de regresie (liniar vs. polinomial grad 2)

## Sursa și semnificația datelor
- Date **reale** din Kaggle: *Forest Surfaces in Romania 1990–2019* (dataset: `gpreda/forest-surfaces-evolution-in-romania-19902019`).
- Seria folosită în analiză: **Category = Total**, **Region = TOTAL**, ani **1990–2019**.
- Unitate: **Thousands hectares** (mii hectare).
- Setul de date folosit efectiv în regresie: `Iachim_Cristian_date.csv` (coloane: `x`=an, `y`=mii ha, 30 observații).

## Modelele comparate
1. **Model liniar simplu**: $\hat y = b_0 + b_1 x$
2. **Model polinomial (grad 2)**: $\hat y = a_0 + a_1 x + a_2 x^2$

## Rezultate principale (rulare pe dataset-ul real)

### Model liniar
- Ecuație estimată: $\hat y = -11556.0445 + 8.9798\,x$
- Indicatori de calitate:
  - $R^2 = 0.865095$
  - $R^2$ ajustat $= 0.860277$
  - p-value(F) $= 1.0571\times 10^{-13}$
- Previziune la $x_{new}=2019$ (an existent în dataset):
  - $\hat y = 6574.2611$
  - Valoare observată: $y=6592.2000$
  - Interval de previziune 95%: $[6505.1771,\ 6643.3450]$
  - Eroare absolută: $|6574.2611-6592.2000|=17.9389$

### Model polinomial (grad 2)
- Ecuație estimată: $\hat y = 1348915.9835 - 1348.4633\,x + 0.3386\,x^2$
- Indicatori de calitate:
  - $R^2 = 0.938566$
  - $R^2$ ajustat $= 0.934015$
  - p-value(F) $= 1.1102\times 10^{-16}$
- Previziune la $x_{new}=2019$:
  - $\hat y = 6620.0848$
  - Valoare observată: $y=6592.2000$
  - Eroare absolută: $|6620.0848-6592.2000|=27.8848$

## Concluzie comparativă și modelul ales
- Modelul polinomial (grad 2) are **$R^2$ ajustat** mai mare (0.9340 vs 0.8603) și reziduuri cu dispersie mai mică, indicând o potrivire globală mai bună pe seria 1990–2019.
- Pentru verificarea punctuală la anul 2019, modelul liniar are eroare mai mică (17.94 vs 27.88), dar alegerea finală se bazează pe potrivirea globală și pe $R^2$ ajustat.

**Model ales**: **MODEL POLINOMIAL (grad 2)**.

## Fișiere incluse / generate
- `Iachim_Cristian_proiect_regresie.py` (cod rulabil)
- `Iachim_Cristian_regresie.ipynb` (notebook cu rulare + grafice)
- `Iachim_Cristian_forest_surfaces_ro_total_1990_2019.csv` (seria filtrată cu metadate)
- `Iachim_Cristian_date.csv` (x,y folosite în regresie)
- `requirements.txt` (dependințe)
- Grafice `.png` generate de script (fig1–fig7)
