from fastapi import FastAPI, UploadFile, File, HTTPException
from contextlib import asynccontextmanager
import uvicorn
import numpy as np
import tensorflow as tf
from preprocessing import AudioPreprocessor
from pathlib import Path
import tempfile
import subprocess
import os
import json
from datetime import datetime
from typing import Optional, Dict, Any
import logging

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Suppress TensorFlow warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
tf.get_logger().setLevel('ERROR')

# Global variables
MODEL: Optional[tf.keras.Model] = None
MODEL_LOADED_AT: Optional[datetime] = None
MODEL_PATH: Optional[Path] = None
MODEL_DIR = Path("models")

# -------------------------------------------------------
#         MODEL ARCHITECTURE (MUST MATCH TRAINING)
# -------------------------------------------------------
def build_model() -> tf.keras.Model:
    """Recreate the model architecture used during training."""
    input_shape = (224, 224, 3)
    
    model = tf.keras.Sequential([
        # Input layer
        tf.keras.layers.Input(shape=input_shape),
        
        # First convolution block
        tf.keras.layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.MaxPooling2D((2, 2)),
        tf.keras.layers.Dropout(0.25),
        
        # Second convolution block
        tf.keras.layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.MaxPooling2D((2, 2)),
        tf.keras.layers.Dropout(0.25),
        
        # Third convolution block
        tf.keras.layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.MaxPooling2D((2, 2)),
        tf.keras.layers.Dropout(0.25),
        
        # Flatten and dense layers
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(256, activation='relu'),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.Dropout(0.5),
        
        # Output layer: 4 classes
        tf.keras.layers.Dense(4, activation='softmax')
    ])
    
    # Compile with the same settings as training
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    return model


# -------------------------------------------------------
#                MODEL LOADING
# -------------------------------------------------------
def find_latest_model_run() -> Optional[Path]:
    """Find the most recent model run directory."""
    if not MODEL_DIR.exists():
        logger.warning(f"Model directory {MODEL_DIR} does not exist")
        return None
    
    runs = list(MODEL_DIR.glob("run_*"))
    if not runs:
        logger.warning(f"No model runs found in {MODEL_DIR}")
        return None
    
    # Get the most recent run by modification time
    try:
        latest_run = max(runs, key=lambda p: p.stat().st_mtime)
        return latest_run
    except Exception as e:
        logger.error(f"Error finding latest run: {e}")
        return None


def is_valid_model_file(filepath: Path) -> bool:
    """Check if a file is a valid model file."""
    if not filepath.exists():
        return False
    
    # Check file size - model files should be reasonably large
    min_size = 10 * 1024  # 10KB minimum
    file_size = filepath.stat().st_size
    if file_size < min_size:
        logger.warning(f"File too small: {filepath} ({file_size} bytes)")
        return False
    
    return True


def load_model() -> bool:
    """Load the most recent valid model."""
    global MODEL, MODEL_LOADED_AT, MODEL_PATH
    
    try:
        # Find the latest run directory
        latest_run = find_latest_model_run()
        if latest_run is None:
            logger.error("No model runs found. Train a model first.")
            return False
        
        logger.info(f"Latest model run: {latest_run}")
        
        # Try to load model files in order of preference
        model_files = [
            latest_run / "model.keras",  # Preferred format
            latest_run / "model.h5",     # Legacy format
        ]
        
        loaded = False
        for model_file in model_files:
            if model_file.exists() and is_valid_model_file(model_file):
                try:
                    logger.info(f"Loading model from: {model_file}")
                    MODEL = tf.keras.models.load_model(model_file)
                    MODEL_PATH = model_file
                    MODEL_LOADED_AT = datetime.now()
                    loaded = True
                    logger.info(f"✓ Model loaded successfully from {model_file}")
                    break
                except Exception as e:
                    logger.warning(f"Failed to load {model_file}: {str(e)[:100]}")
        
        # If no complete model file, try loading weights
        if not loaded:
            weights_file = latest_run / "model.weights.h5"
            if weights_file.exists() and is_valid_model_file(weights_file):
                try:
                    logger.info(f"Loading weights from: {weights_file}")
                    MODEL = build_model()
                    MODEL.load_weights(str(weights_file))
                    MODEL_PATH = weights_file
                    MODEL_LOADED_AT = datetime.now()
                    loaded = True
                    logger.info("✓ Weights loaded into model architecture")
                except Exception as e:
                    logger.error(f"Failed to load weights: {e}")
        
        if not loaded:
            logger.error("No valid model files found in the latest run")
            return False
        
        # Verify model works
        logger.info(f"Model input shape: {MODEL.input_shape}")
        logger.info(f"Model output shape: {MODEL.output_shape}")
        logger.info(f"Model parameters: {MODEL.count_params():,}")
        
        # Quick test prediction
        try:
            dummy_input = np.random.randn(1, *MODEL.input_shape[1:]).astype(np.float32)
            _ = MODEL.predict(dummy_input, verbose=0)
            logger.info("✓ Model test prediction successful")
        except Exception as e:
            logger.warning(f"Model test prediction failed: {e}")
            # Don't fail completely - might be shape mismatch
        
        return True
        
    except Exception as e:
        logger.error(f"Error loading model: {e}", exc_info=True)
        MODEL = None
        return False


# -------------------------------------------------------
#                LIFESPAN MANAGEMENT
# -------------------------------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Manage application startup and shutdown."""
    # Startup
    logger.info("=" * 60)
    logger.info("Starting Audio Classification API")
    logger.info(f"TensorFlow version: {tf.__version__}")
    logger.info(f"Model directory: {MODEL_DIR.absolute()}")
    logger.info("=" * 60)
    
    # Load model on startup
    if load_model():
        logger.info("✓ API started with model loaded")
    else:
        logger.warning("⚠ API started without model. Use /retrain endpoint to train a model.")
    
    yield
    
    # Shutdown
    logger.info("Shutting down Audio Classification API...")


# -------------------------------------------------------
#                FASTAPI APP
# -------------------------------------------------------
app = FastAPI(
    title="Respiratory Sound Classification API",
    description="API for classifying respiratory sounds into 4 categories: normal, crackle, wheeze, both",
    version="2.0.0",
    lifespan=lifespan
)


# -------------------------------------------------------
#                PREPROCESSOR
# -------------------------------------------------------
preprocessor = AudioPreprocessor(
    target_sr=22050,
    n_mels=128,
    n_fft=2048,
    hop_length=512,
    duration=3.0,
    target_shape=(224, 224)
)

PREDICTION_LABELS = {
    0: "normal",
    1: "crackle", 
    2: "wheeze",
    3: "both"
}

RETRAIN_TOKEN = os.environ.get("RETRAIN_TOKEN", "changeme")


# -------------------------------------------------------
#                HELPER FUNCTIONS
# -------------------------------------------------------
def preprocess_audio_for_model(audio_path: str) -> Optional[np.ndarray]:
    """Preprocess audio file for model prediction."""
    try:
        # Generate mel-spectrogram
        spec = preprocessor.generate_mel_spectrogram(audio_path)
        if spec is None:
            return None
        
        # Convert to numpy array
        x = np.array(spec, dtype=np.float32)
        
        # Normalize to [0, 1]
        x_min, x_max = x.min(), x.max()
        if x_max > x_min:
            x = (x - x_min) / (x_max - x_min)
        
        # Add channel dimension if needed
        if x.ndim == 2:
            # Model expects 3 channels (RGB)
            x = np.stack([x, x, x], axis=-1)
        
        # Resize to model input shape
        if MODEL is not None:
            target_height, target_width = MODEL.input_shape[1:3]
            if x.shape[0] != target_height or x.shape[1] != target_width:
                x = tf.image.resize(x, [target_height, target_width]).numpy()
        
        # Add batch dimension
        x = np.expand_dims(x, axis=0)
        
        return x
        
    except Exception as e:
        logger.error(f"Error preprocessing audio: {e}")
        return None


# -------------------------------------------------------
#                ENDPOINTS
# -------------------------------------------------------
@app.get("/")
async def root():
    """Root endpoint with API information."""
    return {
        "message": "Respiratory Sound Classification API",
        "version": "2.0.0",
        "status": "operational",
        "timestamp": datetime.now().isoformat(),
        "model_loaded": MODEL is not None,
        "model_loaded_at": MODEL_LOADED_AT.isoformat() if MODEL_LOADED_AT else None,
        "endpoints": {
            "health": "/health",
            "model_status": "/model-status",
            "model_info": "/model-info",
            "predict": "/predict (POST)",
            "retrain": "/retrain (POST)",
            "docs": "/docs",
            "redoc": "/redoc"
        }
    }


@app.get("/health")
async def health():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "service": "audio-classification-api",
        "timestamp": datetime.now().isoformat(),
        "model_loaded": MODEL is not None,
        "model_loaded_at": MODEL_LOADED_AT.isoformat() if MODEL_LOADED_AT else None
    }


@app.get("/model-status")
async def model_status():
    """Get current model status."""
    latest_run = find_latest_model_run()
    
    return {
        "model_loaded": MODEL is not None,
        "model_path": str(MODEL_PATH) if MODEL_PATH else None,
        "model_loaded_at": MODEL_LOADED_AT.isoformat() if MODEL_LOADED_AT else None,
        "latest_run": str(latest_run) if latest_run else None,
        "available_runs": [
            {
                "name": run.name,
                "path": str(run),
                "modified": datetime.fromtimestamp(run.stat().st_mtime).isoformat()
            }
            for run in sorted(MODEL_DIR.glob("run_*"), key=lambda p: p.stat().st_mtime, reverse=True)
        ] if MODEL_DIR.exists() else []
    }


@app.get("/model-info")
async def model_info():
    """Get detailed model information."""
    if MODEL is None:
        raise HTTPException(status_code=404, detail="Model not loaded")
    
    # Get model summary as string
    summary_lines = []
    MODEL.summary(print_fn=lambda x: summary_lines.append(x))
    model_summary = "\n".join(summary_lines)
    
    # Get layer information
    layers_info = []
    for i, layer in enumerate(MODEL.layers):
        layers_info.append({
            "index": i,
            "name": layer.name,
            "type": layer.__class__.__name__,
            "trainable": layer.trainable,
            "output_shape": layer.output_shape,
        })
    
    return {
        "model_loaded": True,
        "model_path": str(MODEL_PATH) if MODEL_PATH else None,
        "model_loaded_at": MODEL_LOADED_AT.isoformat() if MODEL_LOADED_AT else None,
        "input_shape": MODEL.input_shape,
        "output_shape": MODEL.output_shape,
        "num_layers": len(MODEL.layers),
        "trainable_params": MODEL.count_params(),
        "layers": layers_info,
        "summary": model_summary
    }


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    """Make a prediction on an audio file."""
    # Check if model is loaded
    if MODEL is None:
        raise HTTPException(
            status_code=503,
            detail="Model not available. Please train a model first using /retrain endpoint."
        )
    
    # Validate file
    if not file.filename:
        raise HTTPException(status_code=400, detail="No file provided")
    
    allowed_extensions = {'.wav', '.mp3', '.flac', '.ogg', '.m4a'}
    file_ext = Path(file.filename).suffix.lower()
    if file_ext not in allowed_extensions:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file format. Allowed: {', '.join(allowed_extensions)}"
        )
    
    # Save uploaded file temporarily
    temp_file = None
    try:
        # Create temporary file
        suffix = file_ext or '.wav'
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            content = await file.read()
            tmp.write(content)
            temp_file = tmp.name
        
        # Preprocess audio
        logger.info(f"Processing file: {file.filename}")
        model_input = preprocess_audio_for_model(temp_file)
        
        if model_input is None:
            raise HTTPException(
                status_code=400, 
                detail="Could not process audio file. Please check the file format and content."
            )
        
        # Make prediction
        logger.info(f"Making prediction with input shape: {model_input.shape}")
        predictions = MODEL.predict(model_input, verbose=0)
        probabilities = predictions[0]
        
        # Get top prediction
        top_class_idx = int(np.argmax(probabilities))
        top_class_label = PREDICTION_LABELS.get(top_class_idx, f"class_{top_class_idx}")
        confidence = float(probabilities[top_class_idx])
        
        # Prepare response
        result = {
            "prediction": top_class_label,
            "confidence": confidence,
            "probabilities": {
                PREDICTION_LABELS.get(i, f"class_{i}"): float(probabilities[i])
                for i in range(len(probabilities))
            },
            "timestamp": datetime.now().isoformat(),
            "file_name": file.filename,
            "file_size": len(content),
            "input_shape": model_input.shape
        }
        
        logger.info(f"Prediction complete: {top_class_label} ({confidence:.2%})")
        return result
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Prediction error: {e}", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(e)}"
        )
    finally:
        # Clean up temporary file
        if temp_file and os.path.exists(temp_file):
            try:
                os.unlink(temp_file)
            except:
                pass


@app.post("/retrain")
async def retrain(token: str, force: bool = False):
    """Trigger model retraining."""
    if token != RETRAIN_TOKEN:
        raise HTTPException(status_code=401, detail="Invalid token")
    
    try:
        # Check if training script exists
        train_script = Path("train.py")
        if not train_script.exists():
            raise HTTPException(
                status_code=404,
                detail="train.py not found. Please create a training script."
            )
        
        # Optional: Force cleanup of old models
        if force:
            logger.info("Force flag set - checking for old corrupted models")
        
        # Start training process
        logger.info("Starting model training process...")
        process = subprocess.Popen(
            ["python", "train.py"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            cwd=os.getcwd()
        )
        
        logger.info(f"Training process started with PID: {process.pid}")
        
        return {
            "status": "training_started",
            "process_id": process.pid,
            "timestamp": datetime.now().isoformat(),
            "message": "Model training started in background.",
            "note": "Check server logs for training progress."
        }
        
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="train.py not found")
    except Exception as e:
        logger.error(f"Failed to start training: {e}", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"Failed to start training process: {str(e)}"
        )


@app.get("/train-status")
async def train_status():
    """Check training status (simplified version)."""
    # Note: For a production system, you'd want to implement
    # proper process tracking and status monitoring
    return {
        "training_in_progress": False,  # Simplified
        "message": "For detailed training status, check the server logs.",
        "last_training_start": None,
        "suggestion": "Implement proper training status tracking for production use."
    }


@app.post("/reload-model")
async def reload_model():
    """Manually reload the model."""
    logger.info("Manual model reload requested")
    success = load_model()
    
    if success:
        return {
            "status": "success",
            "message": "Model reloaded successfully",
            "model_loaded_at": MODEL_LOADED_AT.isoformat() if MODEL_LOADED_AT else None,
            "model_path": str(MODEL_PATH) if MODEL_PATH else None
        }
    else:
        raise HTTPException(
            status_code=500,
            detail="Failed to reload model. Check logs for details."
        )


@app.get("/list-models")
async def list_models():
    """List all available model runs."""
    if not MODEL_DIR.exists():
        return {"models": [], "message": "Model directory does not exist"}
    
    runs = list(MODEL_DIR.glob("run_*"))
    if not runs:
        return {"models": [], "message": "No model runs found"}
    
    models_info = []
    for run in sorted(runs, key=lambda p: p.stat().st_mtime, reverse=True):
        model_files = []
        for file in run.glob("*"):
            if file.is_file():
                model_files.append({
                    "name": file.name,
                    "size": file.stat().st_size,
                    "modified": datetime.fromtimestamp(file.stat().st_mtime).isoformat()
                })
        
        models_info.append({
            "name": run.name,
            "path": str(run),
            "modified": datetime.fromtimestamp(run.stat().st_mtime).isoformat(),
            "files": model_files,
            "is_current": (MODEL_PATH and MODEL_PATH.parent == run) if MODEL_PATH else False
        })
    
    return {
        "models": models_info,
        "current_model": str(MODEL_PATH) if MODEL_PATH else None
    }


# -------------------------------------------------------
#                ERROR HANDLERS
# -------------------------------------------------------
@app.exception_handler(HTTPException)
async def http_exception_handler(request, exc):
    """Handle HTTP exceptions."""
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "error": exc.detail,
            "timestamp": datetime.now().isoformat(),
            "path": request.url.path
        }
    )


@app.exception_handler(Exception)
async def generic_exception_handler(request, exc):
    """Handle generic exceptions."""
    logger.error(f"Unhandled exception: {exc}", exc_info=True)
    return JSONResponse(
        status_code=500,
        content={
            "error": "Internal server error",
            "timestamp": datetime.now().isoformat(),
            "path": request.url.path
        }
    )


# -------------------------------------------------------
#                STARTUP
# -------------------------------------------------------
if __name__ == "__main__":
    # Add JSONResponse import at the top if not already there
    from fastapi.responses import JSONResponse
    
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8000,
        log_level="info",
        reload=False  # Set to True for development
    )