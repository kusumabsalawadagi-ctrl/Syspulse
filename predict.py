"""
predict.py
----------
Standalone prediction script.
Run: python predict.py
It shows how to use the saved model to predict on new system readings.
"""

import numpy as np
import pandas as pd
import joblib

# =============================================================================
# Load the saved model and scaler
# =============================================================================
model  = joblib.load("models/rf_model.pkl")
scaler = joblib.load("models/scaler.pkl")

FEATURES = ["cpu_usage", "memory_usage", "temperature",
            "disk_io", "network_usage", "error_rate", "uptime_hours"]

# =============================================================================
# Health Score Calculation
# =============================================================================
def calculate_health_score(features: dict) -> float:
    """
    Returns a health score between 0 and 100.
    Higher = healthier system.
    Based on deviation from 'safe' thresholds.
    """
    # Safe ranges (max safe value for each metric)
    safe_limits = {
        "cpu_usage"    : 80,
        "memory_usage" : 80,
        "temperature"  : 80,
        "disk_io"      : 75,
        "network_usage": 80,
        "error_rate"   : 5,
        "uptime_hours" : 999  # higher uptime = better
    }

    penalty = 0
    for feat, limit in safe_limits.items():
        val = features[feat]
        if feat == "uptime_hours":
            # Low uptime = bad (system keeps restarting)
            if val < 200:
                penalty += (200 - val) / 200 * 15
        else:
            if val > limit:
                excess = (val - limit) / (100 - limit)  # 0→1
                penalty += excess * (100 / len(safe_limits))

    score = max(0.0, 100.0 - penalty)
    return round(score, 1)

# =============================================================================
# Anomaly Detection (threshold-based)
# =============================================================================
def detect_anomalies(features: dict) -> list:
    """
    Returns a list of anomaly warning strings.
    Simple rule-based checks independent of ML model.
    """
    warnings = []
    if features["cpu_usage"]     > 85: warnings.append("⚠️  CPU usage critically high (>85%)")
    if features["memory_usage"]  > 85: warnings.append("⚠️  Memory usage critically high (>85%)")
    if features["temperature"]   > 85: warnings.append("⚠️  Temperature critically high (>85°C)")
    if features["disk_io"]       > 80: warnings.append("⚠️  Disk I/O overloaded (>80%)")
    if features["network_usage"] > 85: warnings.append("⚠️  Network congestion detected (>85%)")
    if features["error_rate"]    > 5:  warnings.append("⚠️  High error rate detected (>5 errors/min)")
    if features["uptime_hours"]  < 100:warnings.append("⚠️  Very low uptime – system instability suspected")
    return warnings

# =============================================================================
# Maintenance Recommendation
# =============================================================================
def get_recommendation(prediction: int, health_score: float, anomalies: list) -> str:
    """
    Returns a human-readable maintenance recommendation.
    """
    if prediction == 1 or health_score < 30:
        return ("🔴 CRITICAL: Immediate maintenance required! "
                "System is at high risk of failure. Shutdown or failover recommended.")
    elif health_score < 55 or len(anomalies) >= 2:
        return ("🟡 WARNING: Schedule maintenance soon. "
                "Multiple metrics are outside safe ranges. Investigate anomalies.")
    elif health_score < 75:
        return ("🟠 CAUTION: System is under moderate stress. "
                "Monitor closely and plan preventive maintenance.")
    else:
        return ("🟢 HEALTHY: System is operating normally. "
                "Continue regular monitoring. No immediate action needed.")

# =============================================================================
# Main Prediction Function
# =============================================================================
def predict_failure(features: dict) -> dict:
    """
    Given a dict of system metrics, returns prediction details.
    """
    df_input = pd.DataFrame([features], columns=FEATURES)
    df_scaled = scaler.transform(df_input)

    prediction   = model.predict(df_scaled)[0]
    probability  = model.predict_proba(df_scaled)[0][1]  # P(failure)
    health_score = calculate_health_score(features)
    anomalies    = detect_anomalies(features)
    recommendation = get_recommendation(prediction, health_score, anomalies)

    return {
        "prediction"      : int(prediction),
        "prediction_label": "⚠️ Failure Likely" if prediction == 1 else "✅ No Failure",
        "failure_prob"    : round(float(probability) * 100, 1),
        "health_score"    : health_score,
        "anomalies"       : anomalies,
        "recommendation"  : recommendation
    }

# =============================================================================
# Demo: Run with sample inputs
# =============================================================================
if __name__ == "__main__":
    print("=" * 60)
    print("     SYSTEM FAILURE PREDICTION – predict.py")
    print("=" * 60)

    # ── Test Case 1: Healthy system ──────────────────────────────
    healthy_system = {
        "cpu_usage"    : 42.0,
        "memory_usage" : 48.0,
        "temperature"  : 55.0,
        "disk_io"      : 30.0,
        "network_usage": 38.0,
        "error_rate"   : 1.2,
        "uptime_hours" : 720.0
    }
    r1 = predict_failure(healthy_system)
    print("\n📟 Input (Healthy System):", healthy_system)
    print(f"   Prediction   : {r1['prediction_label']}")
    print(f"   Failure Prob : {r1['failure_prob']}%")
    print(f"   Health Score : {r1['health_score']}%")
    print(f"   Anomalies    : {r1['anomalies'] or 'None'}")
    print(f"   Advice       : {r1['recommendation']}")

    # ── Test Case 2: Failing system ───────────────────────────────
    failing_system = {
        "cpu_usage"    : 94.0,
        "memory_usage" : 91.0,
        "temperature"  : 92.0,
        "disk_io"      : 87.0,
        "network_usage": 88.0,
        "error_rate"   : 9.5,
        "uptime_hours" : 85.0
    }
    r2 = predict_failure(failing_system)
    print("\n📟 Input (Failing System):", failing_system)
    print(f"   Prediction   : {r2['prediction_label']}")
    print(f"   Failure Prob : {r2['failure_prob']}%")
    print(f"   Health Score : {r2['health_score']}%")
    print(f"   Anomalies    : {r2['anomalies']}")
    print(f"   Advice       : {r2['recommendation']}")
    print("\n" + "=" * 60)
