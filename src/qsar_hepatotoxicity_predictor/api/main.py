from fastapi import FastAPI
import logging
import joblib
from contextlib import asynccontextmanager
from qsar_hepatotoxicity_predictor.api.routes import router

# Set up logging configuration
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers= [
        logging.StreamHandler()
    ]
)

# Create a lifespan context manager to load the model during application startup and shutdown
@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        app.state.model = joblib.load("models/hepatotoxicity_model.pkl")
        logging.info("Model loaded successfully")
    except Exception as e:
        logging.error(f"Failed to load model: {e}")
        app.state.model = None
    yield
    logging.info("Shutting down API")

# Create an instance of the FastAPI application
app = FastAPI(
    title="QSAR Hepatotoxicity Predictor",
    description="API for predicting the potential hepatotoxicity of molecules using SMILES string",
    version="1.0.0",
    lifespan=lifespan
)

# Create a router to handle API endpoints
app.include_router(router)