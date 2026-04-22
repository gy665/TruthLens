from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from src.api.endpoints import router as api_router



# Métadonnées pour la documentation Swagger (Exigence PDF Page 3)
app = FastAPI(
    title="TruthLens API",
    description="API de détection de Deepfakes avec explicabilité (Grad-CAM)",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_credentials= True,
    allow_methods=["*"],
    allow_headers=["*"],
)

#inclusion des routes

app.include_router(api_router, prefix="/api/v1")

@app.get("/")
def read_root():
    return {"status": "online", "project": "TruthLens"}