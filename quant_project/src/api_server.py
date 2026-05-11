"""
api_server.py — Lightweight Flask API server for the frontend.

Run with:
    cd quant_project
    python src/api_server.py

Endpoints:
    GET  /api/health           — Health check
    GET  /api/predict/latest   — Latest signal from the model
    GET  /api/backtest/oos     — Full OOS backtest results
    GET  /api/features/importance — Feature importance
    GET  /api/performance/rolling — Rolling OOS metrics (30d window)
    GET  /api/data/equity_curve   — Full equity curve data
"""
from flask import Flask, jsonify, request
from flask_cors import CORS
import pandas as pd
import numpy as np
import json, pickle
from pathlib import Path
import sys

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))
from features import build_features, FEATURE_NAMES
from model import load_model, predict, predict_latest, get_feature_importance
from backtest import run_backtest, performance_metrics

app = Flask(__name__)
CORS(app)

DATA_DIR = Path(__file__).parent.parent / 'data'

# ── Load model and data at startup ────────────────────────────────────────
try:
    model = load_model()
    df = pd.read_csv(DATA_DIR / 'features_final.csv', parse_dates=['date'], index_col='date')
    oos_pred_df = pd.read_csv(DATA_DIR / 'oos_predictions.csv', parse_dates=['date'], index_col='date')
    n50 = pd.read_csv(DATA_DIR / 'nifty50_clean.csv', parse_dates=['date'], index_col='date')
    with open(DATA_DIR / 'oos_results.json') as f:
        oos_results = json.load(f)
    READY = True
except Exception as e:
    print(f"Warning: could not load model/data: {e}")
    READY = False


def json_safe(obj):
    """Recursively convert numpy types to Python natives for JSON serialisation."""
    if isinstance(obj, dict):
        return {k: json_safe(v) for k, v in obj.items()}
    elif isinstance(obj, (list, tuple)):
        return [json_safe(v) for v in obj]
    elif isinstance(obj, (np.integer,)):
        return int(obj)
    elif isinstance(obj, (np.floating,)):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, pd.Timestamp):
        return obj.strftime("%Y-%m-%d")
    elif hasattr(obj, "item"):
        return obj.item()
    return obj


@app.route("/api/health")
def health():
    return jsonify({"status": "ok", "model_loaded": READY})


@app.route("/api/predict/latest")
def predict_latest_endpoint():
    if not READY:
        return jsonify({"error": "Model not loaded"}), 503
    X = df[FEATURE_NAMES]
    result = predict_latest(model, X)
    return jsonify(json_safe(result))


@app.route("/api/backtest/oos")
def backtest_oos():
    if not READY:
        return jsonify({"error": "Model not loaded"}), 503

    signals = oos_pred_df["pred"].astype(int)
    rets    = oos_pred_df["bench_ret"]
    bt      = run_backtest(signals, rets)
    metrics = performance_metrics(bt)

    equity = [
        {"date": d.strftime("%Y-%m-%d"), "strategy": float(s), "benchmark": float(b)}
        for d, s, b in zip(bt.index, bt["cum_strat"], bt["cum_bench"])
    ]

    return jsonify(json_safe({
        "metrics": metrics,
        "equity_curve": equity,
        "oos_metrics": oos_results,
    }))


@app.route("/api/features/importance")
def feature_importance():
    if not READY:
        return jsonify({"error": "Model not loaded"}), 503
    imp_df = get_feature_importance(model, FEATURE_NAMES)
    return jsonify(json_safe(imp_df.to_dict(orient="records")))


@app.route("/api/performance/rolling")
def rolling_performance():
    if not READY:
        return jsonify({"error": "Model not loaded"}), 503
    window = int(request.args.get("window", 30))
    
    signals = oos_pred_df["pred"].astype(int)
    rets    = oos_pred_df["bench_ret"]
    bt      = run_backtest(signals, rets)
    
    rolling_sharpe = (
        bt["ret_net"]
        .rolling(window)
        .apply(lambda r: (r.mean() / (r.std() + 1e-9)) * np.sqrt(252), raw=False)
    )
    
    records = [
        {"date": d.strftime("%Y-%m-%d"), "rolling_sharpe": float(v) if not np.isnan(v) else None}
        for d, v in zip(rolling_sharpe.index, rolling_sharpe.values)
    ]
    return jsonify(json_safe(records))


@app.route("/api/data/signal_history")
def signal_history():
    if not READY:
        return jsonify({"error": "Model not loaded"}), 503
    tail = int(request.args.get("n", 60))
    
    X_all = df[FEATURE_NAMES]
    probs, preds = predict(model, X_all.dropna())
    
    result = []
    idx = X_all.dropna().index[-tail:]
    prob_tail = probs[-tail:]
    pred_tail = preds[-tail:]
    
    for d, pr, pd_ in zip(idx, prob_tail, pred_tail):
        result.append({
            "date": d.strftime("%Y-%m-%d"),
            "probability": float(pr),
            "signal": int(pd_),
        })
    return jsonify(result)


if __name__ == "__main__":
    print("Starting NIFTY50 Prediction API on http://localhost:5000")
    print("Endpoints: /api/health, /api/predict/latest, /api/backtest/oos,")
    print("           /api/features/importance, /api/performance/rolling, /api/data/signal_history")
    app.run(debug=False, port=5000, host="0.0.0.0")
