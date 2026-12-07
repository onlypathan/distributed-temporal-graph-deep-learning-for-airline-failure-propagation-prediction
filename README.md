# Airline Network Disruption Prediction Using Temporal Graph Deep Learning



<div align="left">
  <span style="background:#3776AB;color:white;border-radius:12px;padding:8px 16px;">Python</span>
  <span style="background:#E25A1C;color:white;border-radius:12px;padding:8px 16px;">Apache Spark</span>
  <span style="background:#967500;color:white;border-radius:12px;padding:8px 16px;">Hadoop</span>
  <span style="background:#486581;color:white;border-radius:12px;padding:8px 16px;">HDFS</span>
  <span style="background:#1685B5;color:white;border-radius:12px;padding:8px 16px;">Apache Parquet</span>
  <span style="background:#003B57;color:white;border-radius:12px;padding:8px 16px;">SQLite</span>
  <span style="background:#EE4C2C;color:white;border-radius:12px;padding:8px 16px;">PyTorch</span>
  <span style="background:#168579;color:white;border-radius:12px;padding:8px 16px;">GraphSAGE</span>
  <span style="background:#7952B3;color:white;border-radius:12px;padding:8px 16px;">LSTM</span>
  <span style="background:#006699;color:white;border-radius:12px;padding:8px 16px;">Big Data</span>
  <span style="background:#34495E;color:white;border-radius:12px;padding:8px 16px;">Distributed Systems</span>
  <span style="background:#E25A1C;color:white;border-radius:12px;padding:8px 16px;">Spark RDD</span>
  <span style="background:#189FDD;color:white;border-radius:12px;padding:8px 16px;">XGBoost</span>
  <span style="background:#673AB7;color:white;border-radius:12px;padding:8px 16px;">Deep Learning</span>
  <span style="background:#00897B;color:white;border-radius:12px;padding:8px 16px;">Machine Learning</span>
  <span style="background:#D35400;color:white;border-radius:12px;padding:8px 16px;">PySpark</span>
  <span style="background:#2C3E50;color:white;border-radius:12px;padding:8px 16px;">HPC</span>
  <span style="background:#00796B;color:white;border-radius:12px;padding:8px 16px;">Data Engineering</span>
</div>

**Project Lead:** Rizwan Ahasan Pathan  
**Team:** Sangwoo Choi, Junhyeon Song, Romee Stephens  
**Source:** Final Report — [Final Report](final-report.pdf)

## Overview

This project investigates system-wide airline disruptions using daily directed airport graphs, cascade simulation and spatiotemporal deep learning. The final report describes approximately 63 million US domestic flight records from 2015–2024, obtained from the [Bureau of Transportation Statistics](https://www.transtats.bts.gov/).

## Methodology

- Deduplicate flight records, handle missing values and outliers, and engineer features.
- Convert processed SQLite records to Parquet using Apache Spark.
- Construct daily airport graphs and compute structural and operational metrics.
- Label disruption days using total delay above the 90th percentile, cancellation rate above 5%, or at least 20% of airports experiencing high delay.
- Simulate cascading delays and train conventional and graph-based models.

![Pipeline](images/Airline-Disruption-Prediction-Pipeline-2.webp)

## Model Architecture

GraphSAGE learns airport representations from neighboring nodes. Global mean pooling creates daily graph embeddings, and an LSTM models sequences of seven days. The final report describes a chronological 60/20/20 split, weighted loss, 20 epochs, batch size 16 and learning rate 0.001.

## Reported Results

These values are transcribed from the final report, not independently reproduced.
<div align="center">
<table>
  <tr>
    <th>Model (report terminology)</th>
    <th>ROC-AUC</th>
    <th>Precision</th>
    <th>Recall</th>
  </tr>
  <tr>
    <td>Logistic Regression</td>
    <td>0.7057</td>
    <td>0.8675</td>
    <td>0.1978</td>
  </tr>
  <tr>
    <td>XGBoost</td>
    <td>—</td>
    <td>0.5056</td>
    <td>0.9835</td>
  </tr>
  <tr>
    <td>GraphSAGE–LSTM</td>
    <td>~0.835</td>
    <td>—</td>
    <td>—</td>
  </tr>
</table>
</div>

<p align="center">
  <img src="images/model_comparison.png" width="49%" valign="middle" align="middle"><img src="images/roc_curve.png" width="49%" valign="middle" align="middle">
</p>

<p align="center">
  <img src="images/confusion_matrix.png" width="50%">
</p>

## Cascade Simulation

Delay shocks are simulated across connected airports to investigate network-wide propagation.

<p align="center">
  <img src="images/cascade_visualization.png" width="98%">
</p>

## Repository Structure

- `src/`: all seven final Python scripts, including configuration.
- `notebooks/`: all four final preprocessing notebooks.
- `images/`: five figures extracted directly from the final report.
- `/`: original final project report.

## Installation and Usage

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

A compatible Java/Spark installation and sufficient storage and memory are required. Dependency versions have not been validated. Run the four preprocessing notebooks in numerical order after obtaining the source data and preparing their expected input paths. The final submission does not include the raw data or a complete acquisition/database-building workflow; the required processed SQLite database must be prepared separately.

Place the database at `airline_bulk_filtered/airline_data_2015_2024_processed.db` (table `airline_data`) relative to the project root, then run:

```bash
export AIRLINE_PROJECT_ROOT="$PWD"
export BaseYear=2015_2024
python src/01.py
python src/02_graph_matrix.py
python src/03_disruption.py
python src/04_A_logistic_regression.py
python src/04_b_xgboost.py
python src/05_03_LSTM.py
```

## Reproducibility and Implementation Notes

- The final report calls the baseline Logistic Regression, but `04_A_logistic_regression.py` actually uses `RandomForestClassifier`. The filename and implementation are retained; the reported baseline scores cannot be independently attributed to this script.
- The report describes HDFS and multi-node processing; the supplied scripts configure local Spark execution. No Slurm scripts are present in the final submission.
- The report frames the task as daily disruption classification. The LSTM script constructs historical windows; prospective forecasting performance and leakage prevention have not been independently validated.
- Only path portability and directory organization were changed in the Python source. The four notebooks and final PDF are unchanged. No earlier project versions were used.
- The complete training pipeline was not executed because the source dataset is absent. Python syntax and notebook JSON were checked.

## References

- Watts (2002), [A simple model of global cascades on random networks](https://doi.org/10.1073/pnas.082090499).
- Hamilton, Ying and Leskovec (2017), [Inductive Representation Learning on Large Graphs](https://arxiv.org/abs/1706.02216).
