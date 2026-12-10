def classify_incidents(row):
    """
    Classify potential infrastructure incidents using monitoring metrics.
    """
    #Only classify observations flagged as anomalies
    if row["anomaly"]!= -1:
        return "Normal"
    if row["cpu_usage"] >= 90:
        return"High CPU Usage"
    elif row["memory_usage"] >= 90:
        return"Memory Pressure"
    elif row["disk_usage"] >= 90:
        return"Disk Capacity Issue"
    elif row["response_time"] >= 1000:
        return"Application Latency"
    elif row["error_count"] >= 10:
        return"High Application Errors"
    else:
        return"Unclassified Anomaly"
    