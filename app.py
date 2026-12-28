"""
app.py
------
Flask web application for the System Failure Prediction project.
Run: python app.py
Then open: http://127.0.0.1:5000
"""

from flask import Flask, render_template, request
from predict import predict_failure   # reuse our prediction logic

app = Flask(__name__)

@app.route("/", methods=["GET", "POST"])
def index():
    result = None

    if request.method == "POST":
        # ── Read form values (with defaults if empty) ──────────────
        try:
            features = {
                "cpu_usage"    : float(request.form.get("cpu_usage",     50)),
                "memory_usage" : float(request.form.get("memory_usage",  50)),
                "temperature"  : float(request.form.get("temperature",   55)),
                "disk_io"      : float(request.form.get("disk_io",       30)),
                "network_usage": float(request.form.get("network_usage", 40)),
                "error_rate"   : float(request.form.get("error_rate",     1)),
                "uptime_hours" : float(request.form.get("uptime_hours", 500)),
            }
            result = predict_failure(features)
            result["features"] = features   # pass back to template for display
        except Exception as e:
            result = {"error": str(e)}

    return render_template("index.html", result=result)

if __name__ == "__main__":
    # debug=True lets you see errors in browser during development
    app.run(debug=True, port=5000)
