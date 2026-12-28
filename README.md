# ⚡ SysPulse – Early Failure Prediction in Systems Using Machine Learning

A beginner-friendly college mini-project that uses a **Random Forest Classifier**
to predict whether a system is about to fail based on real-time system metrics.

---

## 📁 Project Structure

```
project/
├── generate_dataset.py     ← Creates synthetic dataset (dataset.csv)
├── train_model.py          ← Cleans data, trains & evaluates model, saves graphs
├── predict.py              ← Standalone prediction with Health Score & recommendations
├── app.py                  ← Flask web application
├── dataset.csv             ← Generated after running generate_dataset.py
├── models/
│   ├── rf_model.pkl        ← Saved Random Forest model
│   └── scaler.pkl          ← Saved feature scaler
├── static/
│   └── graphs/             ← Saved visualization graphs
│       ├── confusion_matrix.png
│       ├── feature_importance.png
│       ├── roc_curve.png
│       ├── feature_distributions.png
│       └── correlation_heatmap.png
└── templates/
    └── index.html          ← Flask HTML template
```

---

## 🚀 How to Run the Project (Step-by-Step)

### Step 1 – Install dependencies

```bash
pip install pandas numpy scikit-learn matplotlib seaborn flask joblib
```

### Step 2 – Generate the dataset

```bash
python generate_dataset.py
```
✅ Creates `dataset.csv` with 2000 rows of simulated system metrics.

### Step 3 – Train the model

```bash
python train_model.py
```
✅ Trains the Random Forest classifier, prints accuracy, saves model + 5 graphs.

### Step 4 – Test predictions from command line

```bash
python predict.py
```
✅ Shows predictions for a healthy and a failing system.

### Step 5 – Launch the web app

```bash
python app.py
```
Then open your browser at: **http://127.0.0.1:5000**

---

## 📊 Features

| Feature           | Description                          | Safe Range   |
|-------------------|--------------------------------------|--------------|
| cpu_usage         | CPU utilization (%)                  | 0 – 80 %     |
| memory_usage      | RAM utilization (%)                  | 0 – 80 %     |
| temperature       | CPU/System temperature (°C)          | 30 – 80 °C   |
| disk_io           | Disk read/write load (%)             | 0 – 75 %     |
| network_usage     | Network bandwidth usage (%)          | 0 – 80 %     |
| error_rate        | Errors per minute                    | 0 – 5        |
| uptime_hours      | Hours since last reboot              | > 200 hrs    |

---

## 🧠 How It Works

1. **Data Generation** – Synthetic data simulates real server telemetry.
2. **Preprocessing** – Missing values filled with median; features scaled.
3. **Model** – Random Forest with 100 trees, balanced class weights.
4. **Health Score** – Rule-based score (0–100%) from safe-range deviations.
5. **Anomaly Detection** – Threshold checks independent of the ML model.
6. **Recommendations** – CRITICAL / WARNING / CAUTION / HEALTHY tiers.

---

## 🧪 Sample Input & Expected Output

### Healthy System
```
cpu_usage=42, memory_usage=48, temperature=55,
disk_io=30, network_usage=38, error_rate=1.2, uptime_hours=720
```
```
Prediction   : ✅ No Failure
Failure Prob : 0.0%
Health Score : 100.0%
Anomalies    : None
Advice       : 🟢 HEALTHY – Continue regular monitoring.
```

### Failing System
```
cpu_usage=94, memory_usage=91, temperature=92,
disk_io=87, network_usage=88, error_rate=9.5, uptime_hours=85
```
```
Prediction   : ⚠️ Failure Likely
Failure Prob : 100.0%
Health Score : 51.7%
Anomalies    : CPU critical, Memory critical, Temperature critical, ...
Advice       : 🔴 CRITICAL – Immediate maintenance required!
```

---

## 🎓 Viva Questions & Answers

**Q: Why Random Forest?**
A: It handles non-linear data, is robust to outliers, gives feature importances, and doesn't need much tuning.

**Q: What is the Health Score?**
A: A rule-based 0–100% score computed from how far each metric deviates from its safe threshold. Independent of the ML model.

**Q: What is anomaly detection here?**
A: Threshold-based checks — if any metric exceeds its safe limit, a warning is raised. This is separate from the ML prediction.

**Q: Why StandardScaler?**
A: Random Forest doesn't strictly need scaling, but it helps the scaler be reusable when deploying with other models later.

**Q: How is class imbalance handled?**
A: With `class_weight='balanced'` in RandomForestClassifier, which increases the weight of the minority class (failures).
