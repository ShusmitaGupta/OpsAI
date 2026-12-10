from src.recommendation_engine import recommend_action

def test_cpu_recommendation():
    result = recommend_action("High CPU Usage")

    assert result ==("Check CPU-intensive processes and review server workload.")

def test_memory_recommendation():
    result = recommend_action("Memory Pressure")

    assert result ==("Identify memory-consuming applications and check for memory leaks.")

def test_normal_recommendation():
    result = recommend_action("Normal")

    assert result ==("No immediate action required. Continue monitoring.")

def test_unknown_incidents():
    result = recommend_action("Uknown Incident.")

    assert result ==("Manual investigation recommended.")