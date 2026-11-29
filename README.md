# Forecasting Beijing PM2.5 One Hour Ahead: MLP Regression with Feature Engineering

Mini project for **AIC205A Machine Learning-II** (ANN / MLP).
Authors: Sambal Agarwal (24ETAI410060), Vaibhavi Bale (24ETAI410082). Course Leader: Dr. Swetha K. B.

An MLP (24-64-32-1, ReLU, 3,713 parameters) forecasts hourly PM2.5 one hour ahead at the Aotizhongxin station
(UCI Beijing Multi-Site Air Quality, id 501), and the forecasts are binned into air-quality categories (China HJ 633-2012).
The two concepts demonstrated are **MLP regression** and **feature engineering**.

## Main results (test set, Mar 2016 - Feb 2017, mean ± std over 5 seeds)

| Model | MAE (µg/m³) | RMSE (µg/m³) |
| --- | --- | --- |
| Persistence (next hour = current hour) | 10.430 | 19.270 |
| Linear regression | 10.516 | 18.243 |
| **MLP final** | **9.968 ± 0.073** | **17.809 ± 0.112** |

- MLP R² = 0.955. MAE and RMSE are clearly better than both baselines (computed rule: gap larger than 2 standard deviations).
- On the hardest hours (PM2.5 of 190 µg/m³ or more) the MLP is a **tie** with the baselines.
- AQI category accuracy: MLP 0.834, linear 0.832, persistence 0.831 (a tie). 7,054 of 8,450 test hours in the correct category.
- Most of the gain comes from the engineered target (predicting the one-hour change), the Huber loss, lag features and early stopping.

## Honest notes

- Test numbers were seen during the experiments; every choice was made on validation data.
- The Huber delta and the weight initialisation were not tuned; no dropout or L2 was tried.
- Spreads come from 3 to 5 seeds, so the tie / real verdict is a rough rule.
- The dashboard is a **static snapshot** of the test year, not a live system.

## Repository layout

| Path | Content |
| --- | --- |
| `ML_Assignment_experiment.ipynb` | the lab notebook: all experiments in the order they were run, kept as evidence |
| `ML Assignment.ipynb` | the clean notebook: the winning pipeline only, with 27 self-checks |
| `PRSA_Data_Aotizhongxin_20130301-20170228.csv` | raw data (UCI, id 501) |
| `cleaned_data/` | cleaned and feature-engineered tables |
| `experiment_results/` | results of all experiments (62 rows, 8 groups) |
| `dashboard_data/` | the ten CSV files that feed the dashboards |
| `dashboard.html` | HTML dashboard (open in a browser and choose the `dashboard_data` folder) |
| `final_mlp.keras`, `final_artifacts.joblib` | saved final model (seed 42) and its scalers and settings |
| `*.png`, `epoch_curves.csv`, `feature_ladder.csv`, `model_df_aotizhongxin.csv` | figures and tables used in the report |
| `Forecasting Beijing PM2.5 ... .docx` and `.pptx` | project report and presentation (in the repository root) |
| `findings.md` | full lab log of every step, check and decision |

## How to run

1. Python 3.13.9 and TensorFlow 2.21.0 were used. Install the packages: `pip install -r requirements.txt`.
2. Open the notebooks from the project root (the folder that contains this README). They read and write files with paths relative to that folder.
3. Run the clean notebook (`ML Assignment.ipynb`) with Restart & Run All. The last cell must print `ALL CHECKS TRUE: True`.
   The experiments are not retrained there; their results are loaded from `experiment_results/`.
4. Open `dashboard.html` in a browser (it needs an internet connection for the chart library) and select the `dashboard_data` folder.

TensorFlow can differ in the last digits on another machine. The notebooks were run locally; **Google Colab has not been tested**.

## Data source and references

Data: UCI Machine Learning Repository, *Beijing Multi-Site Air-Quality Data* (id 501),
https://archive.ics.uci.edu/dataset/501/beijing+multi+site+air+quality+data. Please check the licence and citation on that page.
Full references are in the report.
