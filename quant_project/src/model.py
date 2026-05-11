"""
model.py — Model loading and inference utilities.
"""
import pickle
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, Tuple, List

MODEL_PATH = Path(__file__).parent.parent / 'data' / 'final_model.pkl'


def load_model():
    """Load the trained LightGBM model from disk."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found at {MODEL_PATH}. "
            "Run notebook 05 first to train and save the model."
        )
    with open(MODEL_PATH, 'rb') as f:
        return pickle.load(f)


def predict(model, X: pd.DataFrame, threshold: float = 0.5) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate predictions from the model.

    Returns
    -------
    probs : array of shape (n,) — probability of Up move
    preds : array of shape (n,) — binary prediction (0 or 1)
    """
    probs = model.predict_proba(X)[:, 1]
    preds = (probs >= threshold).astype(int)
    return probs, preds


def predict_latest(model, X: pd.DataFrame) -> Dict:
    """
    Return a structured prediction for the most recent row in X.
    Used by the API endpoint and the frontend.
    """
    latest = X.iloc[[-1]].dropna(axis=1)
    if latest.empty or latest.isnull().any(axis=1).all():
        return {'error': 'Insufficient data for latest prediction'}
    
    probs, preds = predict(model, X.iloc[[-1]])
    prob = float(probs[0])
    pred = int(preds[0])
    
    confidence_label = (
        'High' if prob > 0.65 or prob < 0.35 else
        'Medium' if prob > 0.55 or prob < 0.45 else
        'Low'
    )
    
    return {
        'date': X.index[-1].strftime('%Y-%m-%d'),
        'signal': 'UP' if pred == 1 else 'DOWN',
        'probability': prob,
        'confidence': confidence_label,
        'feature_values': X.iloc[-1].to_dict(),
    }


def get_feature_importance(model, feature_names: List[str]) -> pd.DataFrame:
    """Return normalised feature importance as a DataFrame."""
    gain = model.booster_.feature_importance(importance_type='gain')
    split = model.booster_.feature_importance(importance_type='split')
    
    imp_df = pd.DataFrame({
        'feature': feature_names,
        'gain_importance': gain / (gain.sum() + 1e-9),
        'split_importance': split / (split.sum() + 1e-9),
    }).sort_values('gain_importance', ascending=False)
    
    return imp_df
