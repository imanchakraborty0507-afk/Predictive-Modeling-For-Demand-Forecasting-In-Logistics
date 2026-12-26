# Predictive Modeling for Demand Forecasting in Logistics

## Project overview
This beginner-friendly project uses historical daily shipment demand to predict logistics demand. It uses a Random Forest regression model and compares it with a simple seasonal-naive baseline.

**Dataset:** `data/logistics_demand.csv` (simulated, 730 daily observations from 2024-01-01 to 2025-12-30). It is synthetic and is provided for learning; it is not company or real-world operational data.

## Folder structure
```text
logistics_demand_forecasting/
├── data/
│   └── logistics_demand.csv
├── docs/
│   └── Demand_Forecasting_Project_Report.docx
├── outputs/
│   ├── actual_vs_predicted.png
│   ├── feature_importance.png
│   ├── model_metrics.csv
│   └── predictions.csv
├── src/
│   └── train_forecast.py
├── requirements.txt
└── README.md
```

## How to run (Windows)
1. Install Python 3.10 or newer.
2. Open this folder in VS Code.
3. Open Terminal in VS Code.
4. Create a virtual environment:
   `python -m venv .venv`
5. Activate it:
   `.\.venv\Scripts\activate`
6. Install packages:
   `pip install -r requirements.txt`
7. Run:
   `python src/train_forecast.py`

The script regenerates the evaluation CSV files and charts in `outputs/`.

## Dataset columns
- `date`: date of observation.
- `demand`: daily number of shipments (target variable).
- `promotion`: 1 when a promotional event is simulated, otherwise 0.
- `holiday_period`: 1 for selected high-impact holiday periods, otherwise 0.

## Method
Calendar variables, promotions, holiday indicators, previous-day demand (`lag_1`), same-day-last-week demand (`lag_7`), and a seven-day rolling mean/standard deviation are used as predictors. The first 80% of time-ordered observations are used for training and the final 20% for testing.

## Important interpretation
This is a one-step-ahead evaluation: at each test date, demand observed on earlier dates is available to calculate lag and rolling features. It is not a 30-day recursive forecast. For a real logistics deployment, replace the simulated dataset with verified company/public data and test on multiple time periods.
