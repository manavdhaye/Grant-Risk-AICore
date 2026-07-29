from flask import Flask, request, jsonify
import os
import json
import joblib
import pandas as pd
from config import (
    MODEL_PATH,
    METADATA_PATH,
    TRAIN_DATA_PATH,
    SPONSOR_MASTER_PATH,
    HOST,
    PORT,
    DEBUG
)
from predictor import predict_from_json

app = Flask(__name__)

# -------------------------------------------------------
# Model Paths
# -------------------------------------------------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "model")

# MODEL_PATH = os.path.join(MODEL_DIR, "xgb_model.pkl")
# METADATA_PATH = os.path.join(MODEL_DIR, "model_metadata.json")
# TRAIN_DATA_PATH = os.path.join(MODEL_DIR, "Grant_Reimbursement_Model_DF.csv")
# SPONSOR_MASTER_PATH = os.path.join(
#     MODEL_DIR,
#     "DIM_GMSPONSOR_Sponsor.csv"
# )

# -------------------------------------------------------
# Load Artifacts Once
# -------------------------------------------------------

print("Loading model...")

xgb_model = joblib.load(MODEL_PATH)

with open(METADATA_PATH, "r") as f:
    metadata = json.load(f)

feature_cols = metadata["feature_cols"]

train_ranges = pd.DataFrame(
    {
        col: [
            metadata["train_ranges_min"][col],
            metadata["train_ranges_max"][col],
        ]
        for col in metadata["train_ranges_min"]
    },
    index=["min", "max"],
)

train_data = pd.read_csv(TRAIN_DATA_PATH)

print("Model Loaded Successfully.")

# -------------------------------------------------------
# Health Endpoint
# -------------------------------------------------------

@app.route("/health", methods=["GET"])
def health():

    return jsonify(
        {
            "status": "healthy",
            "model": "Grant Risk Classification",
            "version": "1.0"
        }
    )

# -------------------------------------------------------
# Prediction Endpoint
# -------------------------------------------------------

@app.route("/v1/predict", methods=["POST"])
def predict():

    try:

        request_json = request.get_json()

        if request_json is None:
            return jsonify(
                {
                    "error": "JSON body is required."
                }
            ), 400

        result = predict_from_json(
            input_json=request_json,
            sponsor_master_path=SPONSOR_MASTER_PATH,
            train_data=train_data,
            xgb_model=xgb_model,
            feature_cols=feature_cols,
            train_ranges=train_ranges,
        )

        return jsonify(result)

    except Exception as e:

        return jsonify(
            {
                "status": "error",
                "message": str(e)
            }
        ), 500


# -------------------------------------------------------
# Run Flask
# -------------------------------------------------------

if __name__ == "__main__":
    app.run(
    host="0.0.0.0",
    port=9001,
    debug=False
)   