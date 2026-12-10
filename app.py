import streamlit as st

import sklearn
st.write("Cloud scikit-learn version:", sklearn.__version__)

import pandas as pd
import plotly.express as px
import joblib

from sklearn.ensemble import IsolationForest

from src.incident_classifier import classify_incidents
from src.recommendation_engine import recommend_action

#Configure dashboard
st.set_page_config(
    page_title="OpsAI",
    page_icon="🤖",
    layout="wide"
)

#Dashboard Heading
st.title("🤖 OpsAI")
st.subheader("AI-Based IT Infrastructure Monitoring and Anomaly Detection")

#Load infrastructure monitoring dataset
df = pd.read_csv("data/server_metrics.csv")

print("Actual CSV columns:", df.columns.tolist())

#Clean column names
df.columns = df.columns.str.strip().str.lower()

#Replace spaces with underscores
df.columns = df.columns.str.replace(" ","_")

#Rename column if necessary
df = df.rename(columns={
    "cpu": "cpu_usage",
    "memory": "memory_usage",
    "disk": "disk_usage"
   ''' "cpu usage": "cpu_usage",
    "memory usage": "memory_usage",
    "disk usage": "disk_usage"'''
})

#Display actual column names
st.write("Columns:", df.columns.tolist())

#Convert timestamp to datetime
df['timestamp'] = pd.to_datetime(df["timestamp"])

#Display dataset
st.header("📊 Infrastructure Monitoring data")

st.dataframe(df, use_container_width=True)

#Display basic statistics
st.header("📈Infrastructure Performance Summary")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Average CPU Usage", f"{df['cpu_usage'].mean():.2f}%")

with col2:
    st.metric("Average Memory Usage", f"{df['memory_usage'].mean():.2f}%")

with col3:
    st.metric("Average Disk Usage", f"{df['disk_usage'].mean():.2f}%")


#CPU Utilization Graph
st.header("🖥️ CPU Utilization")

#Automatically identify the CPU Column
cpu_column = next(
    (col for col in df.columns if "cpu" in col.lower()),
    None
)

if cpu_column:
    st.write("CPU Column Found:", cpu_column)

    fig_cpu = px.line(
    df,
    x="timestamp",
    y=cpu_column,
    title="CPU Usage Over Time",
    markers=True
    )

    st.plotly_chart(fig_cpu, use_container_width=True)

else: 
    st.error("CPU column not found!")
    st.write("Available columns:", df.columns.tolist())

#Memory Utilization Graph
st.header("🚍 Memory Utilization")

fig_memory = px.line(
    df,
    x="timestamp",
    y="memory_usage",
    title="Memory Usage Over Time",
    markers=True
)

st.plotly_chart(fig_memory, use_container_width=True)

#Disk Utilization Graph
st.header("💽 Disk Utilization")

fig_disk = px.line(
    df,
    x="timestamp",
    y="disk_usage",
    title="Disk Usage Over Time",
    markers=True
)

st.plotly_chart(fig_disk, use_container_width=True)

#---------------------------------------------------------
#AI-Based Anomaly Detection
#---------------------------------------------------------

st.header("🤖 AI-Based Anomaly Detection")

#Load the larger monitoing dataset
ml_df = pd.read_csv("data/server_metrics_large.csv")

#Select machine learning features
features = [
    "cpu_usage",
    "memory_usage",
    "disk_usage",
    "response_time",
    "error_count"
]

X = ml_df[features]

#Load the previously trained model
@st.cache_resource
def load_model():
    return joblib.load("models/isolation_forest.joblib")

#Retrieve saved model and features names
model_bundle = load_model()

model = model_bundle["model"]
saved_features = model_bundle["features"]

#Prepare features in the same order used durig training
X = ml_df[saved_features]

#Predict Anomalies
ml_df["anomaly"] = model.predict(X)

#Calculate anomaly scores
ml_df["anomaly_score"] = model.decision_function(X)

#Convert predictions into readable labels
ml_df["status"] = ml_df["anomaly"].map({
    1: "Normal",
    -1: "Anomaly"
})

#Classify detected infrastructure anomalies
ml_df["incident_type"] = ml_df.apply(
    classify_incidents,
    axis=1
)

#Generate troubleshooting recommendations
ml_df["recommendation"] = ml_df["incident_type"].apply(
    recommend_action
)

#Dispaly summary
total_records = len(ml_df)

total_anomalies = (ml_df["anomaly"] == -1).sum()

total_normal = (ml_df["anomaly"] == 1).sum()

col1, col2, col3 = st.columns(3)

with col1: 
    st.metric("Total Records", total_records)

with col2: 
    st.metric("Normal Records", total_normal)

with col3: 
    st.metric("Detected Anomalies", total_anomalies)

#Display anomaly detection results
st.subheader("Anomaly Detection Results")

st.dataframe(
    ml_df[
        [
            "timestamp",
            "cpu_usage",
            "memory_usage",
            "disk_usage",
            "response_time",
            "error_count",
            "status",
            "incident_type",
            "recommendation",
            "anomaly_score"
        ]
    ]
)


#----------------------------------------------------------
#Anomaly Visualization
#----------------------------------------------------------

st.header("📊 AI Anomaly Visualization")

#Convert timestamp to datetime
ml_df["timestamp"] = pd.to_datetime(ml_df["timestamp"])

#create interactive anomaly graph
fig_anomaly = px.scatter(
    ml_df,
    x="timestamp",
    y="cpu_usage",
    color="status",
    color_discrete_map={
        "Normal": "green",
        "Anomaly": "red"
    },
    title="CPU Utilization with AI-Detected Anomalies",
    hover_data=[
        "memory_usage",
        "disk_usage",
        "response_time",
        "error_count",
        "anomaly_score"
    ]
)

st.plotly_chart(fig_anomaly, use_container_width=True)

#---------------------------------------------------------
#Display only anomalies records
#---------------------------------------------------------

st.header("🚨Detected Infrastructure Anomalies")

#Filter anomalous records
anomalies = ml_df[ml_df["anomaly"] == -1]

#Display anomaly count
st.write("Total anomalies Detected:", len(anomalies))

#Display only anomalous records
if not anomalies.empty:
    st.dataframe(
        anomalies[
            [
                "timestamp",
                "cpu_usage",
                "memory_usage",
                "disk_usage",
                "response_time",
                "error_count",
                "status",
                "incident_type",
                "recommendation",
                "anomaly_score" 
            ]      
        ],
        use_container_width=True
    )
else:
    st.success("No anomalies detected!")

#----------------------------------------------------------
#Incident Classification Summary
#----------------------------------------------------------

st.header("🚨Infrastructure Incident Summary")

#Select only ML_detected anomalies
incident_df = ml_df[ml_df["anomaly"] == -1]

#Count each incident category
incident_counts = (
    incident_df["incident_type"]
    .value_counts()
    .reset_index()
)

#Rename columns for readability
incident_counts.columns = ["Incident_Type", "Count"]

#Display incident Summary
st.subheader("Incident Distributions")

st.dataframe(
    incident_counts,
    use_container_width=True
)

#Create incident distribution chart
if not incident_counts.empty:
    fig_incidents = px.bar(
        incident_counts,
        x="Incident_Type",
        y="Count",
        color="Incident_Type",
        title="Detected Imfrastructure Incidents"
    )

    st.plotly_chart(
        fig_incidents,
        use_container_width=True
    )
else:
    st.success("No infrastructure anomalies detected!")    