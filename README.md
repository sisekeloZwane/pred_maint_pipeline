# Predictive Maintenance Pipeline
A Data Engineering pipeline that ingests sensor data from a REST API into a SQLite database, cleans and transforms it, runs SQL analysis, and trains a model to predict equipment failure.

## Pipeline Stages
API Server (Flask)
1. Ingestion    : validates schema, loads data into raw_sensor_data table
2. Transform    : cleans data, engineers features, writes to feature_data table
3. SQL Analysis : 10 queries against the database, saves report to outputs/
4. Model        : trains RandomForest classifier with cross-validation
5. Visuals      : generates charts from database data


All stages read from and write to a SQLite database. Each run is logged to a `pipeline_runs` audit table.


## Project Structure
```
pred_maint/
├── api_server.py           
├── run_pipeline.py         
├── config.yaml             
├── requirements.txt
│
├── src/
│   ├── ingestion/
│   │   ├── api_client.py   
│   │   └── ingest.py       
│   ├── transform/
│   │   └── transform.py    
│   ├── analysis/
│   │   ├── sql_analysis.py 
│   │   ├── model.py        
│   │   └── visuals.py      
│   ├── storage/
│   │   └── database.py     
│   ├── orchestration/
│   │   └── pipeline.py     
│   └── utils/
│       ├── config.py       
│       └── logger.py      
│
├── data/                   
├── outputs/                
└── logs/                  
```
---

## Setup

**1. Download the dataset**
Get `ai4i2020.csv` from [Kaggle](https://www.kaggle.com/datasets/stephanmatzka/predictive-maintenance-dataset-ai4i-2020) and place it in `data/`.

**2. Install dependencies**
```
pip install -r requirements.txt
```
**3. Run with API server (2 terminals)**

### Terminal 1
```
python api_server.py
```
### Terminal 2
```
python run_pipeline.py
```

**4. Run without API server (CSV fallback)**
```
python run_pipeline.py
```
**5. Other run options**
```
python run_pipeline.py --audit  # to show pipeline run history
```
```
python run_pipeline.py --schedule   # to run every 60 minutes

```

## Engineered Features

| Feature | Calculation |
|---------|-------------|
| `temp_diff` | process_temp − air_temp |
| `power_estimate` | RPM × torque |
| `efficiency_ratio` | RPM / torque |
| `wear_rate` | tool_wear / torque |
| `heat_dissipation` | temp_diff × RPM |

---

## Dataset
AI4I 2020 Predictive Maintenance — 10,000 rows, ~3.4% failure rate.
Sensors: air temp, process temp, rotational speed, torque, tool wear.
Failure modes: TWF, HDF, PWF, OSF, RNF.
