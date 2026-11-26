from fastapi import FastAPI, UploadFile, File, HTTPException
from backend.app.services.predictor import predict_image, CLASSES
from fastapi.middleware.cors import CORSMiddleware
from pathlib import Path
from fastapi.staticfiles import StaticFiles

app = FastAPI(
    title="QuickDraw AI API",
    description="API for QuickDraw CNN image classification",
    version="1.0.0"
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://127.0.0.1:5500",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)


@app.get("/model/info")
def model_info():
    return {
        "model": "QuickDraw CNN",
        "framework": "TensorFlow/Keras",
        "input_shape": [28, 28, 1],
        "number_of_classes": len(CLASSES),
        "classes": CLASSES
    }


@app.post("/predict")
async def predict(file: UploadFile = File(...)):

    if file.content_type not in ["image/png", "image/jpeg"]:
        raise HTTPException(
            status_code=400,
            detail="Only PNG and JPEG images are supported"
        )

    image_bytes = await file.read()

    if not image_bytes:
        raise HTTPException(
            status_code=400,
            detail="Image is empty"
        )

    try:
        result = predict_image(image_bytes)
        return result

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=str(error)
        )


FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"
app.mount("/", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")