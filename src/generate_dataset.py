import pandas as pd
import numpy as np

#Make results reproducible
rng = np.random.default_rng(42)

#Number of records
n = 1000

#Generate timestamps
timestamps = pd.date_range(
    start="2026-12-01 00:00:00",
    periods=n,
    freq="5min"
)

#Generate normal server activity
df = pd.DataFrame({
    "timestamp": timestamps,
    "cpu_usage": rng.normal(40,10,n).clip(5,100),
    "memory_usage": rng.normal(50,10,n).clip(5,100),
    "disk_usage": rng.normal(55,8,n).clip(5,100),
    "response_time": rng.normal(150,30,n).clip(10),
    "error_count": rng.poisson(1,n),
    "incident_label": 0
})

#Select 100 random records for simulated incidents
incident_indices = rng.choice(
    n,
    size=100,
    replace=False
)

#Generate different incident types
incident_types = rng.choice(
    ["cpu_spike", "memory_pressure", "disk_pressure", "latency_spike", "error_spike"],
    size=100
)

for idx, incident in zip(incident_indices, incident_types):

    df.loc[idx, "incident_label"] = 1

    if incident == "cpu_spike":
        df.loc[idx,"cpu_usage"] = rng.uniform(90,100)

    elif incident == "memory_pressure":
        df.loc[idx,"memory_usage"] = rng.uniform(90,100)

    elif incident == "disk_pressure":
        df.loc[idx,"disk_usage"] = rng.uniform(90,100)
    
    elif incident == "latency_spike":
        df.loc[idx,"response_time"] = rng.uniform(1500,4000)

    elif incident == "error_spike":
        df.loc[idx,"error_count"] = rng.integers(15,40)

#Save dataset
df.to_csv(
    "data/server_metrics_large.csv",
    index=False
)

print("Dataset generated successfully!")
print("Total records: ",len(df))
print("\nIncident distribution:")
print(df["incident_label"].value_counts())

