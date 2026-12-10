def recommend_action(incident_type):
    """
    Suggest troubleshooting actions based on the classified infrastructure incident.
    """

    recommendation = {
        "High CPU Usage": "Check CPU-intensive processes and review server workload.",

        "Memory Pressure": "Identify memory-consuming applications and check for memory leaks.",

        "Disk Capacity Issue": "Check disk usage, review large files, and investigate storage capacity.",

        "Application Latency": "Check application response time, network latency, and backend services.",

        "High Application Errors": "Review application logs and investigate recurring error message.",

        "Unclassified Anomaly": "Investigate the monitoring metrics and review recent infrastructure changes.",

        "Normal": "No immediate action required. Continue monitoring."
    }

    return recommendation.get(
        incident_type,
        "Manual investigation recommended."
    )