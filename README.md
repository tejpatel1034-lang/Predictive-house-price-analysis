<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/banner-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="assets/banner-light.svg">
  <img src="assets/banner-light.svg" alt="Predictive Insight Engine – House Price Prediction Using Regression Techniques" width="100%"/>
</picture>

<br/>

<a href="https://readme-typing-svg.demolab.com">
  <img src="https://readme-typing-svg.demolab.com?font=Poppins&weight=600&size=22&duration=3200&pause=900&color=FF9933&center=true&vCenter=true&width=760&lines=Predicting+Indian+house+prices+with+Machine+Learning;7+regression+models.+1+clear+winner.;From+Gradient+Descent+to+Regression+Diagnostics;Built+by+Tej+Patel" alt="Typing animation"/>
</a>

<br/>

![Python](https://img.shields.io/badge/Python-3.10%2B-FF9933?style=for-the-badge&logo=python&logoColor=white&labelColor=0B1B3A)
![Scikit-learn](https://img.shields.io/badge/scikit--learn-Regression-138808?style=for-the-badge&logo=scikitlearn&logoColor=white&labelColor=0B1B3A)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-FF9933?style=for-the-badge&logo=jupyter&logoColor=white&labelColor=0B1B3A)
![Status](https://img.shields.io/badge/Status-Completed-138808?style=for-the-badge&labelColor=0B1B3A)
![Domain](https://img.shields.io/badge/Domain-Real%20Estate%20Analytics-3D5AFE?style=for-the-badge&labelColor=0B1B3A)

<br/>

### [▶️ Watch Project Presentation](https://drive.google.com/file/d/1gr3MukYWjyaR2dhHf158UtChMsQooGPX/view?usp=sharing)

<sub>8–10 minute walkthrough · Google Drive</sub>

</div>

<img src="assets/divider.svg" width="100%" alt=""/>

## ✨ At a Glance

<div align="center">

| 🏠 Houses | 🧩 Features | 🤖 Models | 🏆 Best R² | 📉 Best RMSE | 📏 Best MAE |
|:---:|:---:|:---:|:---:|:---:|:---:|
| **4,200** | **10** | **7** | **0.918** | **₹35.5 lakh** | **₹26.0 lakh** |

</div>

> **Headline result:** Multiple Linear Regression, which uses all 10 property features, explains about **91.8%** of the variance in house prices on unseen data. The best single-feature model (`area_sqft` only) reaches an R² of only about **0.56**.

---

## 📑 Table of Contents

1. [Project Overview](#-project-overview)
2. [Problem Statement](#-problem-statement)
3. [Project Objectives](#-project-objectives)
4. [Dataset Description](#-dataset-description)
5. [Technologies Used](#-technologies-used)
6. [Project Folder Structure](#-project-folder-structure)
7. [Methodology](#-methodology)
8. [Machine Learning Algorithms](#-machine-learning-algorithms)
9. [Evaluation Metrics](#-evaluation-metrics)
10. [Results and Model Comparison](#-results-and-model-comparison)
11. [Visualizations](#-visualizations)
12. [Business Applications](#-business-applications)
13. [Project Limitations](#-project-limitations)
14. [Installation Instructions](#-installation-instructions)
15. [How to Run the Project](#-how-to-run-the-project)
16. [Project Presentation Video](#-project-presentation-video)
17. [Author Information](#-author-information)

---

## 🧭 Project Overview

**Predictive Insight Engine** is an end-to-end supervised machine learning project that predicts **residential house prices in INR** from property characteristics such as area, bedrooms, bathrooms, location score, age, distance from the city, lot size, garage, pool and renovation history.

The project walks through the full data science workflow, from data cleaning and exploratory analysis to simple, multiple and polynomial regression. It also covers **gradient descent implemented from scratch with NumPy**, bias-variance analysis, regression diagnostics, model comparison and model saving with Joblib.

| | |
|---|---|
| **Role** | Junior Data Scientist |
| **Domain** | Real Estate Analytics |
| **Type** | Supervised Machine Learning · Regression |
| **Environment** | VS Code · Jupyter Notebook |
| **Duration** | 6 hours |

---

## 🎯 Problem Statement

A real estate analytics company wants to **estimate residential property prices from historical housing data**. House prices depend on many factors at once, including area in square feet, bedrooms, bathrooms, location score, property age, distance from the city, garage and pool availability, lot size and renovation history.

The goal is to build regression models that predict house prices accurately and support **data-driven real estate decisions**.

---

## 🚀 Project Objectives

- ✅ Load, inspect and clean the housing dataset
- ✅ Explore feature distributions and relationships through EDA
- ✅ Build **Simple, Multiple and Polynomial (degree 2 and 3)** regression models
- ✅ Implement **Batch, Stochastic and Mini-Batch Gradient Descent** manually
- ✅ Evaluate with **MSE, MAE, RMSE, R² and Adjusted R²**
- ✅ Analyse the **bias-variance trade-off** (underfitting vs overfitting)
- ✅ Run **regression diagnostics** (residuals, Q-Q plot, Shapiro-Wilk, VIF)
- ✅ Select and **save the best model** for reuse

---

## 🗂️ Dataset Description

The dataset has **4,200 rows × 12 columns**. The data-quality checks in the notebook found:

| Check | Result |
|---|---|
| Missing values | **0** in every column |
| Duplicate rows | **0** |
| Categorical columns | **None**. All columns are numeric, and `has_garage` and `has_pool` are already 0/1 flags |

**Target variable:** `house_price_inr`  
**Excluded from features:** `house_id`, which is only an identifier and is never used for prediction.

| Column | Description | Type | Mean |
|---|---|---|---:|
| `house_id` | Unique identifier (not used as a feature) | int | — |
| `area_sqft` | Built-up area in square feet | int | 1,667.4 |
| `bedrooms` | Number of bedrooms (1–7) | int | 3.70 |
| `bathrooms` | Number of bathrooms (1–6) | int | 2.83 |
| `location_score` | Location quality score (1–10) | float | 5.61 |
| `age_years` | Age of the property in years | int | 23.8 |
| `distance_city_km` | Distance from the city centre (km) | float | 18.2 |
| `lot_size_sqft` | Plot size in square feet | int | 3,366.3 |
| `has_garage` | Garage available (1 = yes) | binary | 0.64 |
| `has_pool` | Swimming pool available (1 = yes) | binary | 0.10 |
| `renovation_years_ago` | Years since last renovation | int | — |
| `house_price_inr` | **Target:** house price in ₹ | int | — |

**Train/test split:** 80% training (3,360 houses) and 20% testing (840 houses), with `random_state=42`.

```mermaid
pie showData title Train / Test Split (4,200 houses)
    "Training set" : 3360
    "Testing set" : 840
```

---

## 🛠️ Technologies Used

<div align="center">

![Python](https://img.shields.io/badge/Python-FF9933?style=flat-square&logo=python&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-138808?style=flat-square&logo=pandas&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-3D5AFE?style=flat-square&logo=numpy&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-FF9933?style=flat-square&logoColor=white)
![Seaborn](https://img.shields.io/badge/Seaborn-138808?style=flat-square&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-3D5AFE?style=flat-square&logo=scikitlearn&logoColor=white)
![SciPy](https://img.shields.io/badge/SciPy-FF9933?style=flat-square&logo=scipy&logoColor=white)
![Statsmodels](https://img.shields.io/badge/Statsmodels-138808?style=flat-square&logoColor=white)
![Joblib](https://img.shields.io/badge/Joblib-3D5AFE?style=flat-square&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-FF9933?style=flat-square&logo=jupyter&logoColor=white)
![VS Code](https://img.shields.io/badge/VS%20Code-138808?style=flat-square&logo=visualstudiocode&logoColor=white)
![Git](https://img.shields.io/badge/Git-3D5AFE?style=flat-square&logo=git&logoColor=white)
![GitHub](https://img.shields.io/badge/GitHub-6E7681?style=flat-square&logo=github&logoColor=white)

</div>

---

## 📁 Project Folder Structure

```text
Predictive_Insight_Engine/
│
├── data/
│   ├── raw/
│   │   └── house_price_dataset.csv
│   └── processed/
│
├── notebooks/
│   └── Predictive_Insight_Engine.ipynb
│
├── images/                      # charts used in this README
│   ├── distributions.gif
│   ├── gradient_descent_comparison.png
│   ├── r2_score_comparison.png
│   ├── training_vs_testing_error.png
│   ├── residual_distribution.png
│   ├── residuals_vs_predicted.png
│   └── qq_plot_residuals.png
│
├── assets/                      # animated README banner (light + dark) & divider
│   ├── banner-light.svg
│   ├── banner-dark.svg
│   └── divider.svg
│
├── models/
│   └── best_house_price_model.pkl
│
├── reports/
│   └── final_report.md
│
├── requirements.txt
├── README.md
└── .gitignore
```

---

## 🔬 Methodology

```mermaid
flowchart LR
    A[📥 Load Data<br/>4,200 × 12] --> B[🧹 Clean<br/>missing · duplicates · dtypes]
    B --> C[📊 EDA<br/>distributions · correlation]
    C --> D[🎯 Feature / Target<br/>drop house_id]
    D --> E[✂️ Train-Test Split<br/>80 / 20 · seed 42]
    E --> F[🤖 Train 7 Models]
    F --> G[📏 Evaluate<br/>MSE · MAE · RMSE · R²]
    G --> H[⚖️ Bias-Variance<br/>& Diagnostics]
    H --> I[🏆 Select Best Model]
    I --> J[💾 Save with Joblib]

    style A fill:#FF9933,stroke:#0B1B3A,color:#000
    style B fill:#FFFFFF,stroke:#0B1B3A,color:#000
    style C fill:#138808,stroke:#0B1B3A,color:#fff
    style D fill:#FF9933,stroke:#0B1B3A,color:#000
    style E fill:#FFFFFF,stroke:#0B1B3A,color:#000
    style F fill:#138808,stroke:#0B1B3A,color:#fff
    style G fill:#FF9933,stroke:#0B1B3A,color:#000
    style H fill:#FFFFFF,stroke:#0B1B3A,color:#000
    style I fill:#138808,stroke:#0B1B3A,color:#fff
    style J fill:#3D5AFE,stroke:#0B1B3A,color:#fff
```

### 🎞️ Exploratory Data Analysis (animated feature distributions)

<div align="center">
  <img src="images/distributions.gif" alt="Animated feature distributions" width="85%"/>
</div>

**Key EDA findings (from the correlation analysis):**

| Relationship | Pearson r |
|---|---:|
| `area_sqft` ↔ `house_price_inr` | **0.755** |
| `bedrooms` ↔ `house_price_inr` | 0.645 |
| `bathrooms` ↔ `house_price_inr` | 0.527 |
| `area_sqft` ↔ `bedrooms` *(features are related)* | 0.849 |
| `location_score` ↔ `distance_city_km` | −0.744 |

---

## 🤖 Machine Learning Algorithms

| # | Algorithm | Features used | Notes |
|:-:|---|---|---|
| 1 | **Simple Linear Regression** | `area_sqft` | Baseline. Slope = 14,788.31 ₹/sqft, intercept = −1,163,519.18 |
| 2 | **Multiple Linear Regression** | all 10 features | Selected as the best model |
| 3 | **Polynomial Regression (degree 2)** | `area_sqft` | Adds curvature |
| 4 | **Polynomial Regression (degree 3)** | `area_sqft` | Adds more curvature |
| 5 | **Batch Gradient Descent** | `area_sqft` (scaled) | From scratch with NumPy. lr = 0.01, 1000 epochs |
| 6 | **Stochastic Gradient Descent** | `area_sqft` (scaled) | From scratch. lr = 0.01, 1000 epochs |
| 7 | **Mini-Batch Gradient Descent** | `area_sqft` (scaled) | From scratch. lr = 0.01, 1000 epochs, batch size 16 |

### 🔻 Gradient Descent Comparison

| Method | Final cost (MSE) | Slope* | Intercept* |
|---|---:|---:|---:|
| Batch GD | 6.568175 × 10¹³ | 9,374,999.57 | 23,517,754.36 |
| Stochastic GD | 6.941715 × 10¹³ | 7,904,518.80 | 22,263,529.98 |
| Mini-Batch GD | 6.573653 × 10¹³ | 9,226,653.80 | 23,336,735.54 |

<sub>*Gradient Descent parameters are learned on the scaled `area_sqft` feature, so they are not directly comparable with the raw-unit slope of the scikit-learn model.</sub>

<div align="center">
  <img src="images/gradient_descent_comparison.png" alt="Gradient Descent comparison" width="85%"/>
</div>

**Reading the chart:** Batch GD descends smoothly and converges. Mini-Batch GD reaches almost the same cost with slight noise. Stochastic GD stays noisy around the minimum, as expected from single-sample updates, and ends with the highest cost of the three.

---

## 📏 Evaluation Metrics

| Metric | What it tells you |
|---|---|
| **MSE** | Average squared error. It penalises large mistakes heavily. |
| **MAE** | Average absolute error in ₹. Easy to explain to business users. |
| **RMSE** | Square root of MSE, in the same unit as price (₹). |
| **R² Score** | Share of price variance explained by the model (1.0 is perfect). |
| **Adjusted R²** | R² corrected for the number of features. |

---

## 🏆 Results and Model Comparison

All models were evaluated on the **same 840 test houses**. The notebook verified that the test targets are identical and in the same order across the simple and multiple regression splits.

<div align="center">

| Rank | Model | MSE | MAE (₹) | RMSE (₹) | R² |
|:---:|---|---:|---:|---:|---:|
| 🥇 | **Multiple Linear Regression** | 1.259 × 10¹³ | **2,604,991** | **3,548,650** | **0.9178** |
| 🥈 | Polynomial Degree 3 | 6.694 × 10¹³ | 6,289,615 | 8,181,382 | 0.5629 |
| 🥉 | Polynomial Degree 2 | 6.696 × 10¹³ | 6,292,395 | 8,183,089 | 0.5627 |
| 4 | Simple Linear Regression | 6.699 × 10¹³ | 6,294,594 | 8,184,697 | 0.5625 |
| 5 | Batch Gradient Descent | 6.699 × 10¹³ | 6,294,594 | 8,184,697 | 0.5625 |
| 6 | Mini-Batch Gradient Descent | 6.737 × 10¹³ | 6,310,900 | 8,207,857 | 0.5600 |
| 7 | Stochastic Gradient Descent | 7.299 × 10¹³ | 6,513,935 | 8,543,580 | 0.5233 |

</div>

```mermaid
xychart-beta
    title "R² Score on the Test Set (higher is better)"
    x-axis ["Multiple LR", "Poly 3", "Poly 2", "Simple LR", "Batch GD", "Mini GD", "SGD"]
    y-axis "R² Score" 0 --> 1
    bar [0.918, 0.563, 0.563, 0.563, 0.563, 0.560, 0.523]
```

```mermaid
xychart-beta
    title "RMSE in ₹ Lakh (lower is better)"
    x-axis ["Multiple LR", "Poly 3", "Poly 2", "Simple LR", "Batch GD", "Mini GD", "SGD"]
    y-axis "RMSE (₹ lakh)" 0 --> 100
    bar [35.5, 81.8, 81.8, 81.8, 81.8, 82.1, 85.4]
```

<div align="center">
  <img src="images/r2_score_comparison.png" alt="R² score comparison of regression models" width="85%"/>
</div>

### 💡 What the results say

- **Using more information beats using a fancier curve.** Going from 1 feature to 10 features improved R² from 0.563 to 0.918, and cut RMSE by about 57%. Polynomial terms on `area_sqft` alone added almost nothing (0.5625 → 0.5629).
- **Batch Gradient Descent reproduces the closed-form solution.** Its metrics match Simple Linear Regression exactly, which validates the manual implementation.
- **Adjusted R²** is 0.9168 for Multiple Linear Regression and 0.5620 for Simple Linear Regression.

### 🧮 Multiple Linear Regression: Coefficients

| Feature | Coefficient (₹) | Interpretation (holding others constant) |
|---|---:|---|
| `location_score` | **+3,073,174** | Each +1 location score point is linked to about ₹30.7 lakh higher price |
| `has_pool` | +455,290 | Pool is linked to about ₹4.6 lakh higher price |
| `bedrooms` | +197,643 | Each extra bedroom is linked to about ₹1.98 lakh higher price |
| `bathrooms` | +185,945 | Each extra bathroom is linked to about ₹1.86 lakh higher price |
| `has_garage` | +93,924 | Garage is linked to about ₹0.94 lakh higher price |
| `area_sqft` | +13,796 | Each extra sqft is linked to about ₹13.8k higher price |
| `lot_size_sqft` | +103.5 | Each extra sqft of plot is linked to about ₹104 higher price |
| `renovation_years_ago` | −21,436 | Each year since renovation is linked to about ₹21k lower price |
| `age_years` | −65,609 | Each extra year of age is linked to about ₹66k lower price |
| `distance_city_km` | −98,965 | Each extra km from the city is linked to about ₹99k lower price |

<sub>Coefficients describe statistical association in this dataset, not proven cause and effect.</sub>

---

## 📊 Visualizations

### ⚖️ Bias-Variance Analysis (`area_sqft` models)

| Model | Train MSE | Test MSE | MSE gap | Train R² | Test R² |
|---|---:|---:|---:|---:|---:|
| Simple Linear Regression | 6.568 × 10¹³ | 6.699 × 10¹³ | 1.31 × 10¹² | 0.5723 | 0.5625 |
| Polynomial Degree 2 | 6.566 × 10¹³ | 6.696 × 10¹³ | 1.31 × 10¹² | 0.5725 | 0.5627 |
| Polynomial Degree 3 | 6.564 × 10¹³ | 6.694 × 10¹³ | 1.29 × 10¹² | 0.5726 | 0.5629 |

**Interpretation:** training and testing errors are close (a small generalisation gap) but both are high. This is the signature of **underfitting / high bias**, not overfitting. A single feature cannot capture everything that drives price, and extra polynomial degrees do not fix that. The real improvement came from adding features.

<div align="center">
  <img src="images/training_vs_testing_error.png" alt="Training vs testing error" width="80%"/>
</div>

### 🩺 Regression Diagnostics (Multiple Linear Regression residuals)

<table>
<tr>
<td width="50%"><img src="images/residual_distribution.png" alt="Residual distribution"/></td>
<td width="50%"><img src="images/qq_plot_residuals.png" alt="Q-Q plot of residuals"/></td>
</tr>
<tr>
<td align="center"><b>Residual distribution</b><br/>Mean −70,810.67 · Std 3,547,943.73 · Skew 0.63</td>
<td align="center"><b>Q-Q plot</b><br/>Centre follows the line; both tails, especially the right, drift away</td>
</tr>
</table>

<div align="center">
  <img src="images/residuals_vs_predicted.png" alt="Residuals vs predicted values" width="85%"/>
</div>

| Diagnostic | Result | Honest reading |
|---|---|---|
| **Shapiro-Wilk** | W = 0.9641 · p = 1.7 × 10⁻¹³ | ❌ Residuals deviate from perfect normality |
| **Residual skewness** | 0.63 | Mild right skew (a few under-predicted expensive houses) |
| **Residuals vs predicted** | Visible U-shaped trend and a wider spread at high predicted prices | ⚠️ Some non-linearity and non-constant variance are present |
| **Mean residual** | −70,810.67 | Small compared with a standard deviation of about ₹35.5 lakh |

**Multicollinearity (VIF):**

| Feature | VIF | | Feature | VIF |
|---|---:|---|---|---:|
| `bedrooms` | 5.13 | | `distance_city_km` | 2.27 |
| `area_sqft` | 4.90 | | `has_garage` | 1.07 |
| `bathrooms` | 2.59 | | `age_years` | 1.06 |
| `lot_size_sqft` | 2.32 | | `renovation_years_ago` | 1.06 |
| `location_score` | 2.32 | | `has_pool` | 1.04 |

All VIF values are below the common "severe" threshold of 10. `bedrooms` and `area_sqft` show **moderate** overlap, which is consistent with their 0.85 correlation.

---

## 🏢 Business Applications

- 🏷️ **Price estimation:** quickly estimate a fair listing price for a new property.
- 🔍 **Valuation sanity checks:** flag listings priced far from the model's estimate.
- 📍 **Understanding value drivers:** location score, pool, bathrooms and bedrooms push price up, while age, distance and time since renovation push it down.
- 💼 **Investment screening:** shortlist properties for deeper manual analysis.
- 🏦 **Decision support:** give agents, buyers and lenders a data-backed starting point.

---

## ⚠️ Project Limitations

- **Linear-model assumptions are only partly met.** Residuals are not perfectly normal (Shapiro-Wilk p ≪ 0.05), and the residual plot suggests mild non-linearity and heteroscedasticity.
- **Negative predictions are possible.** For some very small or low-score properties the linear model can output a price below ₹0, so predictions should be clipped or treated with care in production.
- **Error is still sizeable for expensive houses.** The RMSE of about ₹35.5 lakh is an average. Errors widen at high predicted prices.
- **Polynomial and Gradient Descent models use only `area_sqft`.** They are learning exercises and baselines, not production candidates.
- **Polynomial models were not extended to all features**, and no regularisation (Ridge/Lasso) or tree-based models were compared.
- **The data covers only the listed features.** No neighbourhood names, market trends or macroeconomic factors are included, and the project does not claim to represent any specific city.
- Coefficients show **association, not causation**.

**Possible next steps:** Ridge/Lasso, polynomial and interaction terms on all features, log-transforming the target, tree-based ensembles, cross-validation and a small Streamlit demo app.

---

## 💻 Installation Instructions

**1. Clone the repository** *(replace the placeholder with your own GitHub username)*

```powershell
git clone https://github.com/<your-username>/Predictive_Insight_Engine.git
cd Predictive_Insight_Engine
```

**2. Create and activate a virtual environment (Windows PowerShell)**

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

**3. Install dependencies**

```powershell
pip install -r requirements.txt
```

---

## ▶️ How to Run the Project

**1. Launch Jupyter**

```powershell
jupyter notebook
```

**2.** Open `notebooks/Predictive_Insight_Engine.ipynb` and choose **Kernel → Restart & Run All**.

**3. Use the saved model** *(Python, run in a notebook cell or `.py` file)*. Feature order must match the training order exactly.

```python
import joblib
import pandas as pd

model = joblib.load("models/best_house_price_model.pkl")

FEATURES = [
    "area_sqft", "bedrooms", "bathrooms", "location_score", "age_years",
    "distance_city_km", "lot_size_sqft", "has_garage", "has_pool",
    "renovation_years_ago",
]

# Illustrative example values only
new_house = pd.DataFrame([{
    "area_sqft": 1800, "bedrooms": 3, "bathrooms": 2, "location_score": 7.0,
    "age_years": 10, "distance_city_km": 12.0, "lot_size_sqft": 3500,
    "has_garage": 1, "has_pool": 0, "renovation_years_ago": 5,
}])[FEATURES]

print(f"Estimated price: ₹{model.predict(new_house)[0]:,.0f}")
```

> The saved model is a scikit-learn `LinearRegression`. For safest loading, use the same scikit-learn version it was trained with. The model file was created with scikit-learn 1.8.0.

---

## 🎬 Project Presentation Video

<div align="center">

[▶️ Watch Project Presentation](https://drive.google.com/file/d/1gr3MukYWjyaR2dhHf158UtChMsQooGPX/view?usp=sharing)

</div>

**Topics covered (8–10 minutes):** Introduction · Problem Statement · Dataset · Data Preprocessing · Exploratory Data Analysis · Regression Models · Gradient Descent · Model Evaluation · Bias-Variance Analysis · Regression Diagnostics · Business Applications · Conclusion

---

## 👨‍💻 Author Information

<div align="center">

### **Tej Patel**
*Junior Data Scientist · Machine Learning Enthusiast*

[![GitHub](https://img.shields.io/badge/GitHub-Profile-6E7681?style=for-the-badge&logo=github&logoColor=white)](https://github.com/<your-username>)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-Connect-3D5AFE?style=for-the-badge&logo=linkedin&logoColor=white)](https://www.linkedin.com/in/<your-linkedin-id>)
[![Email](https://img.shields.io/badge/Email-Contact-FF9933?style=for-the-badge&logo=gmail&logoColor=white)](mailto:<your-email>)

</div>

<img src="assets/divider.svg" width="100%" alt=""/>

<div align="center">


</div>