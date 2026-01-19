from fastapi import APIRouter, UploadFile, File, HTTPException
import shutil
import os
import torch
import numpy as np
from src.utils.config import RAW_DIR, PROCESSED_DIR, MODELS_DIR
from src.data.preprocessing import extract_faces_from_video
from src.data.dataset import FaceDataset
from src.models.architecture import DeepFakeDetector
from torch.utils.data import DataLoader 


router = APIRouter()


# on charge le moidele ue seule fois au debut 
#on utlise le cuda de gpu plus robuste traitement horizonatle
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = DeepFakeDetector(pretrained=False).to(device)

# mettre le chemin
model_path = os.path.join(MODELS_DIR, "deepfake_model_v1.pth")


# charger les neurones entrainé

if os.path.exists(model_path):
    print(f"📥 Chargement du modèle entraîné depuis : {model_path}")
    #en cas du panne de gpu ou n'existe pas
    model.load_state_dict(torch.load(model_path, map_location= device))
else:
    print("⚠️ ATTENTION : Modèle entraîné non trouvé ! Utilisation du modèle par défaut (non fiable).")
    model = DeepFakeDetector(pretrained=True).to(device)


model.eval()





@router.post("/predict")

async def predict_video(file: UploadFile = File(...)):
    """
    Reçoit une vidéo, l'analyse et renvoie la probabilité de Deepfake.
    """


    # Nettoyage preventif
    
    video_name = file.filename.split('.')[0]
    temp_path = os.path.join(RAW_DIR, f"temp_{file.filename}")
    face_folder = os.path.join(PROCESSED_DIR, f"temp_{video_name}")
    # SAUVEGARDER LA video temporairement 

    os.makedirs(RAW_DIR, exist_ok=True)
    temp_path = os.path.join(RAW_DIR, f"temp_{file.filename}")

    with open(temp_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    


    if os.path.exists(face_folder):
        shutil.rmtree(face_folder)
    # extraire les visges
    extract_faces_from_video(temp_path, PROCESSED_DIR)

    # 3. Dataset
    if not os.path.exists(face_folder) or len(os.listdir(face_folder)) == 0:
        return {"filename": file.filename, "error": "Aucun visage détecté."}
    dataset = FaceDataset(face_folder)
    dataloader = DataLoader(dataset, batch_size= 32, shuffle=False)

    # Faire la preediction
    all_scores = []

    print(f"🧠 Analyse de {len(dataset)} visages...")

    with torch.no_grad():
        for batch in dataloader:
            images = batch.to(device)
            outputs = model(images)
            #on recupere les scores 
            all_scores.extend(outputs.cpu().numpy().flatten())


    # calcul la moyenne des scores

    avg_score = float(np.mean(all_scores))

    #nettoyage et supprimer les fichier temporraires
    if os.path.exists(temp_path):
        os.remove(temp_path)
    if os.path.exists(face_folder):
        shutil.rmtree(face_folder)

    prob_fake = 1.0 - avg_score
    return {
        "filename": file.filename,
        "fake_probability": round(prob_fake, 4),
        "is_fake": prob_fake > 0.5,
        "faces_analyzed": len(dataset),
        "confidence_level": "High" if len(dataset) > 10 else "low"

    }

