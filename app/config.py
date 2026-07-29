import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# -------------------------------------------------------
# Project Directories
# -------------------------------------------------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "model")

# -------------------------------------------------------
# Model Files
# -------------------------------------------------------

MODEL_PATH = os.path.join(MODEL_DIR, "xgb_model.pkl")

METADATA_PATH = os.path.join(
    MODEL_DIR,
    "model_metadata.json"
)

TRAIN_DATA_PATH = os.path.join(
    MODEL_DIR,
    "Grant_Reimbursement_Model_DF.csv"
)

SPONSOR_MASTER_PATH = os.path.join(
    MODEL_DIR,
    "DIM_GMSPONSOR_Sponsor.csv"
)

# -------------------------------------------------------
# Flask Configuration
# -------------------------------------------------------

HOST = "0.0.0.0"
PORT = 9001
DEBUG = False

# -------------------------------------------------------
# AI Core Credentials
# -------------------------------------------------------

AICORE_CLIENT_ID = os.getenv("AICORE_CLIENT_ID")

AICORE_CLIENT_SECRET = os.getenv("AICORE_CLIENT_SECRET")

AICORE_AUTH_URL = os.getenv("AICORE_AUTH_URL")

AICORE_BASE_URL = os.getenv("AICORE_BASE_URL")

AICORE_RESOURCE_GROUP = os.getenv(
    "AICORE_RESOURCE_GROUP",
    "default"
)

# -------------------------------------------------------
# API Information
# -------------------------------------------------------

API_VERSION = "v1"

MODEL_NAME = "Grant Risk Classification"

MODEL_VERSION = "1.0.0"