# 🚅 Shinkansen Bullet Train — Passenger Experience Prediction

## 🏆 Hackathon Result

| Rank | Participant | Accuracy | Submissions |
|---|---|---|---|
| 🥇 1 | Aravindhan K | 0.9565193 | 69 |
| 🥈 2 | Ariraju.N.S. | 0.9562384 | 111 |
| 🥉 **3** | **Vaibhav Shankdhar** | **0.9560418** | **101** |

> **Finished 3rd out of ~2,000 participants** with an accuracy of **95.60%** — just 0.0005 behind 1st place.

---

## 📌 Problem Statement

Japan's Shinkansen (Bullet Train) network wanted to understand **what drives passenger satisfaction** — and predict whether a traveller would be **delighted** with their overall experience.

Given passenger travel data and post-journey survey responses, the goal was to **predict `Overall_Experience`** for each passenger (1 = Delighted, 0 = Not Delighted).

> Understanding satisfaction drivers helps railway operators prioritise service improvements that have the most impact on customer loyalty.

---

## 🗂️ Repository Structure

| File | Description |
|---|---|
| `Shinkansen_Travel_Predictor.ipynb` | Full ML pipeline notebook |
| `Surveydata_train.csv` | Training survey data (94,379 passengers × 17 features) |
| `Traveldata_train.csv` | Training travel data (94,379 passengers × 9 features) |
| `Surveydata_test.csv` | Test survey data for prediction |
| `Traveldata_test.csv` | Test travel data for prediction |
| `Data_dictionary.csv` | Variable descriptions and scale explanations |
| `Sample_Submission.csv` | Submission format reference |
| `Shinkansen_Hackathon_results.png` | Official leaderboard screenshot |

---

## 📊 Dataset Overview

Two datasets merged on `ID` for model building:

### Travel Data (Passenger Info)
| Variable | Description |
|---|---|
| `Gender` | Passenger gender |
| `CustomerType` | Loyal / Disloyal customer |
| `Age` | Passenger age |
| `TypeTravel` | Business / Personal travel |
| `Travel_Class` | Green Car / Ordinary / Eco |
| `Travel_Distance` | Distance travelled (km) |
| `DepartureDelay_in_Mins` | Departure delay in minutes |
| `ArrivalDelay_in_Mins` | Arrival delay in minutes |

### Survey Data (Post-Journey Ratings)
Ordinal ratings (0 = Extremely Poor → 5 = Excellent) for: Seat Comfort, Catering, Platform Location, Onboard WiFi, Onboard Entertainment, Online Support, Online Booking, Onboard Service, Leg Room, Baggage Handling, Check-in Service, Cleanliness, Online Boarding

---

## 🔍 Approach & Methodology

### 1. 🧹 Data Preparation
- Merged Travel and Survey datasets on `ID`
- Separated numerical and categorical features
- Missing value treatment:
  - Numerical → **Median imputation**
  - Categorical → **Mode imputation**
- Ordinal encoding for survey rating columns (0–5 scale)
- One-hot encoding for nominal categorical variables

### 2. 🤖 Models Trained & Compared

| Model | Notes |
|---|---|
| Decision Tree | Baseline with GridSearchCV tuning |
| Random Forest | 300 estimators + GridSearchCV |
| **Bagging Classifier** | **Final winning model** |

### 3. 🎯 Final Model — Bagging with Tuned Random Forest

```python
best_grid_rf = RandomForestClassifier(
    max_depth=9, max_features=8,
    min_samples_leaf=15, min_samples_split=80,
    n_estimators=701
)

Bagging_model = BaggingClassifier(
    base_estimator=best_grid_rf,
    n_estimators=100,
    random_state=1
)
```

### 4. 🔑 Top Features Driving Satisfaction
Online Boarding, Onboard WiFi, and Travel Class were the **top drivers** of passenger satisfaction based on feature importance analysis.

---

## 📈 Model Results

| Model | Train Accuracy | Test Accuracy |
|---|---|---|
| Decision Tree (tuned) | ~93% | ~91% |
| Random Forest (tuned) | ~97% | ~95% |
| **Bagging + RF (final)** | **~99%** | **~95.6%** |

**Hackathon leaderboard: 0.9560418 — 3rd place out of ~2,000 participants**

---

## 🛠️ Tools & Libraries

![Python](https://img.shields.io/badge/Python-3.x-blue?style=flat&logo=python)
![Pandas](https://img.shields.io/badge/Pandas-Data%20Wrangling-green?style=flat)
![Scikit-learn](https://img.shields.io/badge/ScikitLearn-ML-red?style=flat)
![Matplotlib](https://img.shields.io/badge/Matplotlib-Visualization-orange?style=flat)
![Seaborn](https://img.shields.io/badge/Seaborn-Visualization-blue?style=flat)

---

## 🚀 How to Run

1. Clone this repository:
```bash
git clone https://github.com/Shankdhar06/shinkansen-travel-predictor.git
```

2. Install required libraries:
```bash
pip install pandas numpy matplotlib seaborn scikit-learn
```

3. Open the notebook:
```bash
jupyter notebook Shinkansen_Travel_Predictor.ipynb
```

---

## 📬 Connect

[![LinkedIn](https://img.shields.io/badge/LinkedIn-Vaibhav%20Shankdhar-blue?style=flat&logo=linkedin)](https://www.linkedin.com/in/vaibhav-shankdhar-0602)
[![GitHub](https://img.shields.io/badge/GitHub-Profile-black?style=flat&logo=github)](https://github.com/Shankdhar06)
