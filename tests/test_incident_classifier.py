from src.incident_classifier import classify_incidents

def test_high_cpu():
    row = {
        "anomaly": -1,
        "cpu_usage": 95,
        "memory_usage": 50,
        "disk_usage": 55,
        "response_time": 150,
        "error_count": 0
    }

    assert classify_incidents(row) == "High CPU Usage"

def test_memory_pressure():
    row = {
        "anomaly": -1,
        "cpu_usage": 40,
        "memory_usage": 95,
        "disk_usage": 55,
        "response_time": 150,
        "error_count": 0
    }

    assert classify_incidents(row) == "Memory Pressure"

def test_normal():
     row = {
        "anomaly": 1,
        "cpu_usage": 40,
        "memory_usage": 50,
        "disk_usage": 55,
        "response_time": 150,
        "error_count": 0
     }
     
     assert classify_incidents(row) == "Normal"