# EV-Charging-Station-ML-Pipeline
## Problem Statement
Build a two-stage ML pipeline that predicts:
1. Whether an EV charging station is **UP or DOWN**
2. If operational — predict the **expected electricity price**

---

## Pipeline Architecture
User Input
↓
Stage 1 — Logistic Regression → Is station UP or DOWN?
↓
If DOWN → Station not operational ❌
If UP   → Stage 2 — Linear Regression → Predicted Price 💰


## Files
| File | Description |
|---|---|
| `EV_Status_Model.py` | Stage 1 — Classification model |
| `Electric_Price_UP_Model.py` | Stage 2 — Regression model |
| `Final.py` | Integration pipeline with user input |
| `ev_charger_dataset_v2.csv` | Dataset |

---

## Model Comparison

### Stage 1 — Status Prediction (Classification)
| Model | Train Accuracy | Test Accuracy | Selected |
|---|---|---|---|
| Logistic Regression | 91.4% | 86% | ✅ |
| Random Forest | 100% | 99.3% | ❌ Overfit |
| Gradient Boosting | 100% | 100% | ❌ Overfit |
| XGBoost | 100% | 100% | ❌ Overfit |

### Stage 2 — Price Prediction (Regression)
| Model | Train R² | Test R² | Selected |
|---|---|---|---|
| Linear Regression | 0.909 | 0.891 | ✅ |
| XGBoost | 0.993 | 0.794 | ❌ Overfit |
| Gradient Boosting | 0.996 | 0.785 | ❌ Overfit |
| Random Forest | 0.968 | 0.729 | ❌ Overfit |

---

## Why Simple Models Won

Tree based models hit 100% training accuracy but dropped on test data —
classic overfitting. Logistic and Linear Regression showed small healthy
gaps between train and test, indicating genuine learning over memorisation.

---

## Key Learnings

- **100% accuracy is a red flag** — not an achievement
- Always compare Train vs Test performance to detect overfitting
- Simple models win on simple/synthetic data
- Tree models shine on complex, noisy, real world data
- Feature importance reveals the story behind predictions

### Interesting Finding
- Station status is driven by **Maintenance Score** (importance: 6.67)
- Electricity price is driven by **Peak Demand and Time of Day** — exactly how real pricing works!

---

## Dataset Note
Dataset is synthetically generated — confirmed by multiple models
achieving perfect training scores. Real world performance would vary
with noisier data.

---

## Sample Output

### ✅ Station UP — Price Predicted
![UP Output](EV_Charger_UP_Output.png)

### ❌ Station DOWN
![DOWN Output](EV_Charger_Down.png)

---

## Tech Stack
- Python
- Pandas
- Scikit-learn
- XGBoost

## Future Improvements
- Input validation for city names and charger types
- Deploy as web app using Flask or Streamlit
- Test with real world EV charging data
