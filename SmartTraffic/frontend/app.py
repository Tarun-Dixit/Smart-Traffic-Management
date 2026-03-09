# frontend/app.py
from flask import Flask, render_template, request, jsonify, send_from_directory
import requests
import os

BACKEND = os.environ.get("SMART_TRAFFIC_BACKEND", "http://127.0.0.1:5000")

app = Flask(__name__, static_folder="static", template_folder="templates")

# ----------------- pages -----------------
@app.route("/")
def home():
    return render_template("home.html")

@app.route("/predict")
def predict_page():
    return render_template("predict.html")

@app.route("/whatif")
def whatif_page():
    return render_template("whatif.html")

@app.route("/routing")
def routing_page():
    return render_template("routing.html")

@app.route("/aqi")
def aqi_page():
    return render_template("aqi.html")

@app.route("/accident")
def accident_page():
    return render_template("accident.html")

@app.route("/compare")
def compare_page():
    return render_template("compare.html")

# ----------------- static -----------------
@app.route('/static/<path:filename>')
def static_files(filename):
    return send_from_directory(app.static_folder, filename)

# ----------------- simple proxy endpoints to backend to avoid CORS --------------
def backend_get(path):
    url = BACKEND.rstrip("/") + "/" + path.lstrip("/")
    r = requests.get(url, timeout=30)
    return r

def backend_post(path, data):
    url = BACKEND.rstrip("/") + "/" + path.lstrip("/")
    r = requests.post(url, json=data, timeout=30)
    return r

@app.route("/api/<path:path>", methods=["GET","POST"])
def proxy(path):
    try:
        if request.method == "GET":
            r = backend_get(path)
            return (r.text, r.status_code, {'Content-Type': r.headers.get('Content-Type','application/json')})
        else:
            body = request.get_json(silent=True) or {}
            r = backend_post(path, body)
            return (r.text, r.status_code, {'Content-Type': r.headers.get('Content-Type','application/json')})
    except Exception as e:
        return jsonify({"error":"proxy failed","detail": str(e)}), 500

if __name__ == "__main__":
    app.run(port=7000, debug=True)
