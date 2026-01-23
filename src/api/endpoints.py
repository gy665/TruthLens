from fastapi import APIRouter, UploadFile, File, HTTPException
import shutil
import os
import torch
import numpy as np
import cv2
import base64
import yt_dlp
from pydantic import BaseModel
from src.utils.config import RAW_DIR, PROCESSED_DIR, MODELS_DIR
from src.data.preprocessing import extract_faces_from_video
from src.data.dataset import FaceDataset
from src.models.architecture import DeepFakeDetector
from src.models.explainability import GradCAM, overlay_heatmap
from torch.utils.data import DataLoader 



class URLRequest(BaseModel):
    url:str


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


# setup GradCAM
# On cible la dernière couche de convolution d'EfficientNet
target_layer = model.backbone.conv_head
grad_cam = GradCAM(model, target_layer)


def download_video_from_url(url:str, output_folder:str):
    """Télécharge une vidéo depuis une URL (YT, TikTok, etc.)"""
    ydl_opts = {
        'format': 'best[ext=mp4]/best', # On veut du MP4
        'outtmpl': os.path.join(output_folder, 'temp_video.%(ext)s'),
        'quiet': True,
        'no_warnings': True,
        'max_filesize': 50 * 1024 * 1024 # Limite à 50Mo pour ne pas crasher
    }
    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            ydl.download([url])
            return os.path.join(output_folder, 'temp_video.mp4')
    except Exception as e:
        print(f"Erreur telechargment: {e}")
        return None
@router.post("/predict-url")
async def predict_url(request: URLRequest):
    """Route spéciale pour analyser depuis un lien"""
    os.makedirs(RAW_DIR, exist_ok=True)

    # telechargement du video
    video_path = download_video_from_url(request.url, RAW_DIR)
    if not video_path or not os.path.exists(video_path):
        return {"error": "Impossible de telecharger la video(lien invalide )."}
    
    video_name = "web_video"
    face_folder = os.path.join(PROCESSED_DIR, f"temp_{video_name}")
    
    if os.path.exists(face_folder): shutil.rmtree(face_folder)

    extract_faces_from_video(video_path, PROCESSED_DIR)


@router.post("/predict")

async def predict_video(file: UploadFile = File(...)):
    """
    Reçoit une vidéo, l'analyse et renvoie la probabilité de Deepfake.
    """


    # Nettoyage preventif
    
    video_name = os.path.splitext(file.filename)[0] 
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
    dataloader = DataLoader(dataset, batch_size= 1, shuffle=False) # j'ai mis batch 1 pour analyser image par image

    # Faire la preediction
    scores = []
    worst_score = 1.0 # Le score le plus "Fake" (donc le plus proche de 0 pour la classe Real)
    worst_img_tensor = None
    worst_img_path = None
    
    

    print(f"🧠 Analyse de {len(dataset)} visages...")

    for i, batch in enumerate(dataloader):
        images = batch.to(device)
        images.requires_grad = True

        output = model(images)
        score_real = output.item()
        scores.append(score_real)

        # si ce visage est plus fake le score est plus bas

        if  score_real < worst_score:
            worst_score = score_real
            worst_img_tensor = images
            worst_img_path = dataset.face_paths[i]

    # genraation de grad camm sur le pire visage

    heatmap_base64 = None
    if worst_img_tensor is not None:
        heatmap = grad_cam.generate_heatmap(worst_img_tensor)

        # superposer sur imaage originaale
        final_img =  overlay_heatmap(worst_img_path, heatmap)

        # convertir en Base64 pour frontend

        _, buffer = cv2.imencode('.jpg', final_img)
        heatmap_base64 = base64.b64encode(buffer).decode('utf-8')


    

    

    # calcul la moyenne des scores
    if len(scores) == 0:
        print("⚠️ ALERTE: Liste des scores vide malgré les visages détectés.")
        avg_score = 0.5 # Valeur neutre par défaut
    else:

        avg_score = float(np.mean(scores))



    if np.isnan(avg_score):
        print(f"⚠️ ALERTE: Le calcul a donné NaN. Scores bruts : {scores}")
        avg_score = 0.5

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
        "heatmap_base64": heatmap_base64,
        "confidence_level": "High" if len(dataset) > 10 else "Low"

    }

