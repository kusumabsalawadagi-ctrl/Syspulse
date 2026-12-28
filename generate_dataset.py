"""
generate_dataset.py
-------------------
This script generates a synthetic dataset simulating system metrics.
In a real project, this would be replaced with actual collected data.
"""

import numpy as np
import pandas as pd

# Set seed for reproducibility
np.random.seed(42)

# Number of data samples
n_samples = 2000

# -----------------------------------------------
# Generate normal (healthy) system readings
# -----------------------------------------------
n_normal = 1500

cpu_normal       = np.random.normal(loc=45, scale=15, size=n_normal).clip(5, 85)
memory_normal    = np.random.normal(loc=50, scale=12, size=n_normal).clip(10, 80)
temp_normal      = np.random.normal(loc=55, scale=8,  size=n_normal).clip(30, 75)
disk_io_normal   = np.random.normal(loc=30, scale=10, size=n_normal).clip(0, 60)
network_normal   = np.random.normal(loc=40, scale=12, size=n_normal).clip(0, 70)
error_rate_normal= np.random.normal(loc=1,  scale=0.5,size=n_normal).clip(0, 3)
uptime_normal    = np.random.normal(loc=700,scale=150, size=n_normal).clip(100,999)
label_normal     = np.zeros(n_normal, dtype=int)  # 0 = No Failure

# -----------------------------------------------
# Generate abnormal (failure-prone) readings
# -----------------------------------------------
n_failure = 500

cpu_failure       = np.random.normal(loc=88, scale=8,  size=n_failure).clip(70, 100)
memory_failure    = np.random.normal(loc=85, scale=7,  size=n_failure).clip(70, 100)
temp_failure      = np.random.normal(loc=88, scale=6,  size=n_failure).clip(75, 100)
disk_io_failure   = np.random.normal(loc=80, scale=10, size=n_failure).clip(60, 100)
network_failure   = np.random.normal(loc=85, scale=8,  size=n_failure).clip(60, 100)
error_rate_failure= np.random.normal(loc=8,  scale=2,  size=n_failure).clip(4, 15)
uptime_failure    = np.random.normal(loc=200,scale=100, size=n_failure).clip(10, 500)
label_failure     = np.ones(n_failure, dtype=int)   # 1 = Failure

# -----------------------------------------------
# Combine and shuffle the data
# -----------------------------------------------
cpu        = np.concatenate([cpu_normal,        cpu_failure])
memory     = np.concatenate([memory_normal,     memory_failure])
temp       = np.concatenate([temp_normal,       temp_failure])
disk_io    = np.concatenate([disk_io_normal,    disk_io_failure])
network    = np.concatenate([network_normal,    network_failure])
error_rate = np.concatenate([error_rate_normal, error_rate_failure])
uptime     = np.concatenate([uptime_normal,     uptime_failure])
labels     = np.concatenate([label_normal,      label_failure])

# Build DataFrame
df = pd.DataFrame({
    "cpu_usage"       : np.round(cpu,        2),
    "memory_usage"    : np.round(memory,     2),
    "temperature"     : np.round(temp,       2),
    "disk_io"         : np.round(disk_io,    2),
    "network_usage"   : np.round(network,    2),
    "error_rate"      : np.round(error_rate, 2),
    "uptime_hours"    : np.round(uptime,     2),
    "failure"         : labels
})

# Shuffle rows
df = df.sample(frac=1, random_state=42).reset_index(drop=True)

# Introduce ~3% missing values to make it realistic
for col in ["cpu_usage", "memory_usage", "temperature", "disk_io"]:
    mask = np.random.rand(len(df)) < 0.03
    df.loc[mask, col] = np.nan

# Save dataset
df.to_csv("dataset.csv", index=False)
print(f"✅ dataset.csv created with {len(df)} rows.")
print(df.head())
