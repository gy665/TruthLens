from fastapi import APIRouter, UploadFile, File, HTTPException
import shutil
import os
import torch
import numpy as np
from src.utils.config import RAW_DIR, PROCESSED_DIR
from src.utils.config import RAW_DIR, PROCESSED_DIR
from src.data.preprocessing import extract_faces_from_video
from src.data.dataset import FaceDataset
from src.models.architecture import DeepFakeDetector
from torch.utils.data import DataLoader 


router = APIRouter()


# on charge le moidele ue seule fois au debut 
#on utlise le cuda de gpu plus robuste traitement horizonatle
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = DeepFakeDetector(pretrained=True).to(device)
model.eval()# evaulation



@router.post("/predict")

async def predict_video(file: UploadFile = File(...)):
    """
    Reçoit une vidéo, l'analyse et renvoie la probabilité de Deepfake.
    """
    # SAUVEGARDER LA video temporairement 

    os.makedirs(RAW_DIR, exist_ok=True)
    temp_path = os.path.join(RAW_DIR, f"temp_{file.filename}")

    with open(temp_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    # extraire les visges
    video_name = file.filename.split('.')[0]
    extract_faces_from_video(temp_path, PROCESSED_DIR)

    # preparer les donnes pour le modele 
    face_folder = os.path.join(PROCESSED_DIR, f"temp_{video_name}")



    #verification de securite

    if not  os.path.exists(face_folder) or len(os.listdir(face_folder)) == 0:
        return {"filename": file.filename, "error": "Aucun visage détecté dans la vidéo."}
    
    dataset = FaceDataset(face_folder)
    dataloader = DataLoader(dataset, batch_size= 16, shuffle=False)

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

    return {
        "filename": file.filename,
        "fake_probability": round(avg_score, 4),
        "is_fake": avg_score > 0.5,
        "faces_analyzed": len(dataset)

    }

