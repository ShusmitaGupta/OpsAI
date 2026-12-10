# **OpsAI: AI-Based IT Infrastructure Monitoring and Anomaly Detection**

## Live Application
https://opsai-shusmita.streamlit.app/
The application demonstrates AI-based infrastructure anomaly detection using synthetic monitoring data.

## Project Overview

OpsAI is an Al-based IT infrastructure monitoring and anomaly detection application developed as an MCA (Artificial Intelligence) Semester 3 minor project.

The system analyzes infrastructure performance metrics using the Isolation Forest machine learning algorithm.

It provides an interactive Streamlit dashboard for visualizing infrastructure health, detecting anomalies, classifying potential incidents, and recommending troubleshooting actions.

## Key Features
- Infrastructure performance monitoring
- CPU, memory, and disk utilization visualization
- Machine learning-based anomaly detection
- Anomaly scores and interactive graphs
- Rule-based incident classification
- Troubleshooting recommendations
- Incident distribution dashboard


## Technologies Used
- Python
- Pandas
- NumPy
- Scikit-lesm
- Isolation Forest
- Streamlit
- Plotly
- Joblib
- Pytest

## Dataset
The project uses a synthetic infrastructure monitoring dataset containing 1,000 observations: 
- 900 normal observations
- 100 simulated incidents

A separate dataset containing 500 synthetic observations was generated for final model evaluation.

## Model Evaluation
The saved Isolation Forest model achieved the following results on 500 newly generated synthetic observations: 

|Metric|Result|
|---|---|
|Accuracy|98.00%|
|Precision|91.67%|
|Recall|88.00%|
|Fl-score|89.80%|

These results reflect synthetic-data experiments, not production infrastructure performance.


## Installation

Clone the repository:
git clone https://github.com/ShusmitaGupta/OpsAI.git

Navigate to the project:
cd OpsAI

Create a virtual environment:
python -m venv venv

Activate the environment on Windows:
.\venv\Scripts\Activate.ps1

Install dependencies:
python -m pip install -r requirements.txt

Run the Application:
python -m streamlit run app.py

The application should open at:
http://localhost:8501

## Testing
Install Pytest:
python -m pip install pytest

Run the tests:
python -m pytest tests/-v

## Project Screenshots
Screenshots of the working application are available in the screenshots folder.

## Limitations
- Uses synthetic monitoring data
- Does not collect live infrastructure metrics
- Incident classification uses prodefined rules
- Troubleshooting recommendations are rule-based
- Not intended for production deployment

## Future Enhancements
- Real-time infrastructure monitoring
- Integration with cloud monitoring platform
- Automated alert notifiations
- Advanced incident classification
- Root-Cause Analysis

## Academic Project
Program: Master of Computer Applications (MCA)
Semester: III
Project Type: Minor Project
Developed by: Shusmita Gupta