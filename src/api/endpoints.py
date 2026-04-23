from fastapi import APIRouter, UploadFile, File, HTTPException, Depends
import shutil
import os
import torch
import numpy as np
import cv2
import base64
import yt_dlp
import glob
from pydantic import BaseModel
from sqlalchemy.orm import Session # Pour la base de données

from src.utils.config import RAW_DIR, PROCESSED_DIR, MODELS_DIR
from src.data.preprocessing import extract_faces_from_video
from src.data.dataset import FaceDataset
from src.models.architecture import DeepFakeDetector
from src.models.explainability import GradCAM, overlay_heatmap
from torch.utils.data import DataLoader 
from src.api.database import get_db, ScanRecord # Import de la DB

class URLRequest(BaseModel):
    url: str

router = APIRouter()

# on charge le moidele ue seule fois au debut 
# on utlise le cuda de gpu plus robuste traitement horizonatle
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = DeepFakeDetector(pretrained=False).to(device)

# mettre le chemin
model_path = os.path.join(MODELS_DIR, "deepfake_model_v1.pth")

# charger les neurones entrainé
if os.path.exists(model_path):
    print(f"📥 Chargement du modèle entraîné depuis : {model_path}")
    # en cas du panne de gpu ou n'existe pas
    model.load_state_dict(torch.load(model_path, map_location=device))
else:
    print("⚠️ ATTENTION : Modèle entraîné non trouvé ! Utilisation du modèle par défaut (non fiable).")
    model = DeepFakeDetector(pretrained=True).to(device)

model.eval()

# setup GradCAM
# On cible la dernière couche de convolution d'EfficientNet
target_layer = model.backbone.conv_head
grad_cam = GradCAM(model, target_layer)


# --- FONCTION POUR SAUVEGARDER L'HISTORIQUE ---
def save_scan_to_db(db: Session, filename: str, prob: float, is_fake: bool, conf: str, type: str):
    try:
        new_scan = ScanRecord(
            filename=filename,
            fake_probability=prob,
            is_fake=is_fake,
            confidence=conf,
            upload_type=type
        )
        db.add(new_scan)
        db.commit()
        db.refresh(new_scan)
        print("💾 Résultat sauvegardé en base de données.")
    except Exception as e:
        print(f"❌ Erreur sauvegarde DB: {e}")


def download_video_from_url(url: str, output_folder: str):
    """Télécharge une vidéo depuis une URL (YT, TikTok, etc.) de manière robuste."""
    # 1. Nettoyage préventif du dossier
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)
        
    # On supprime les anciens fichiers "web_video" pour éviter les confusions
    for file in os.listdir(output_folder):
        if file.startswith("web_video"):
            try: os.remove(os.path.join(output_folder, file))
            except: pass

    # 2. Configuration Anti-Blocage
    # On demande le fichier "web_video" mais on laisse yt-dlp mettre la bonne extension
    output_template = os.path.join(output_folder, 'web_video.%(ext)s')
    
    ydl_opts = {
        'outtmpl': output_template,
        'format': 'best[ext=mp4]/best', # Essaie MP4, sinon prend le meilleur dispo
        'quiet': True,
        'no_warnings': True,
        'noplaylist': True,
        'max_filesize': 100 * 1024 * 1024, # Max 100 Mo
        # User-Agent pour passer pour un humain
        'http_headers': {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
            'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8',
            'Accept-Language': 'en-us,en;q=0.5',
        }
    }
    
    try:
        print(f"⏳ Tentative de téléchargement : {url}")
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            ydl.download([url])
            
        # 3. Retrouver le fichier téléchargé (quelle que soit son extension)
        # On cherche tout fichier qui commence par "web_video" dans le dossier
        search_pattern = os.path.join(output_folder, "web_video.*")
        found_files = glob.glob(search_pattern)
        
        if found_files:
            # On prend le premier fichier trouvé (ex: web_video.mp4 ou web_video.mkv)
            final_path = found_files[0]
            print(f"✅ Vidéo téléchargée : {final_path}")
            return final_path
        else:
            print("❌ Erreur : Téléchargement fini mais aucun fichier trouvé.")
            return None
            
    except Exception as e:
        print(f"❌ Erreur yt-dlp critique : {e}")
        return None


# --- FONCTION D'ANALYSE COMMUNE ---
def analyze_images_in_folder(face_folder, original_filename):
    """Effectue l'analyse IA sur un dossier d'images déjà extraites"""
    
    # 3. Dataset
    if not os.path.exists(face_folder) or len(os.listdir(face_folder)) == 0:
        return {"error": "Aucun visage détecté. Essayez une vidéo avec un visage plus visible."}
    
    dataset = FaceDataset(face_folder)
    dataloader = DataLoader(dataset, batch_size=1, shuffle=False) # j'ai mis batch 1 pour analyser image par image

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
        if score_real < worst_score:
            worst_score = score_real
            worst_img_tensor = images
            # Sécurité pour éviter index out of range
            if i < len(dataset.image_paths):
                worst_img_path = dataset.image_paths[i]

    # genraation de grad camm sur le pire visage
    heatmap_base64 = None
    if worst_img_tensor is not None and worst_img_path is not None:
        try:
            heatmap = grad_cam.generate_heatmap(worst_img_tensor)
            # superposer sur imaage originaale
            final_img = overlay_heatmap(worst_img_path, heatmap)
            # convertir en Base64 pour frontend
            if final_img is not None:
                _, buffer = cv2.imencode('.jpg', final_img)
                heatmap_base64 = base64.b64encode(buffer).decode('utf-8')
        except Exception as e:
            print(f"Warning GradCAM: {e}")

    # calcul la moyenne des scores
    if len(scores) == 0:
        print("⚠️ ALERTE: Liste des scores vide malgré les visages détectés.")
        avg_score = 0.5 # Valeur neutre par défaut
    else:
        avg_score = float(np.mean(scores))

    if np.isnan(avg_score):
        print(f"⚠️ ALERTE: Le calcul a donné NaN. Scores bruts : {scores}")
        avg_score = 0.5

    prob_fake = 1.0 - avg_score
    
    return {
        "filename": original_filename,
        "fake_probability": round(prob_fake, 4),
        "is_fake": prob_fake > 0.5,
        "faces_analyzed": len(dataset),
        "heatmap_base64": heatmap_base64,
        "confidence_level": "High" if len(dataset) > 10 else "Low"
    }


@router.post("/predict-url")
async def predict_url(request: URLRequest, db: Session = Depends(get_db)):
    """Route spéciale pour analyser depuis un lien"""
    os.makedirs(RAW_DIR, exist_ok=True)

    # telechargement du video
    video_path = download_video_from_url(request.url, RAW_DIR)
    
    if not video_path:
        return {"error": "Impossible de telecharger la video (lien invalide ou inaccessible)."}
    
    # --- CORRECTION NOM DOSSIER ---
    filename = os.path.basename(video_path)
    folder_name = os.path.splitext(filename)[0]
    
    face_folder = os.path.join(PROCESSED_DIR, folder_name)
    
    # Nettoyage
    if os.path.exists(face_folder): shutil.rmtree(face_folder)

    # Extraction (crée le dossier face_folder)
    try:
        extract_faces_from_video(video_path, PROCESSED_DIR)
    except Exception as e:
        return {"error": f"Erreur lors de l'extraction: {e}"}

    # Analyse (Appel de la fonction commune)
    result = analyze_images_in_folder(face_folder, request.url)
    
    # SAUVEGARDE DB
    if "error" not in result:
        save_scan_to_db(db, request.url, result["fake_probability"], result["is_fake"], result["confidence_level"], "url")

    # Nettoyage final
    try: os.remove(video_path)
    except: pass
    try: shutil.rmtree(face_folder)
    except: pass
    
    return result


@router.post("/predict")
async def predict_video(file: UploadFile = File(...), db: Session = Depends(get_db)):
    """
    Reçoit une vidéo, l'analyse et renvoie la probabilité de Deepfake.
    """
    os.makedirs(RAW_DIR, exist_ok=True)
    
    # Nettoyage preventif
    safe_filename = f"temp_{file.filename}"
    temp_path = os.path.join(RAW_DIR, safe_filename)
    
    # Calcul du nom de dossier correspondant
    folder_name = os.path.splitext(safe_filename)[0]
    face_folder = os.path.join(PROCESSED_DIR, folder_name)

    # SAUVEGARDER LA video temporairement 
    with open(temp_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    if os.path.exists(face_folder):
        shutil.rmtree(face_folder)
        
    # extraire les visges
    extract_faces_from_video(temp_path, PROCESSED_DIR)

    # Analyse (Appel de la fonction commune)
    result = analyze_images_in_folder(face_folder, file.filename)

    # SAUVEGARDE DB
    if "error" not in result:
        save_scan_to_db(db, file.filename, result["fake_probability"], result["is_fake"], result["confidence_level"], "file")

    # nettoyage et supprimer les fichier temporraires
    try: os.remove(temp_path)
    except: pass
    try: shutil.rmtree(face_folder)
    except: pass

    return result


# --- ROUTE : ANALYSE D'IMAGE DIRECTE ---
@router.post("/predict-image")
async def predict_image(file: UploadFile = File(...), db: Session = Depends(get_db)):
    """
    Reçoit une image de visage, l'analyse et renvoie la probabilité de Deepfake.
    """
    os.makedirs(RAW_DIR, exist_ok=True)
    
    # Vérifier le type de fichier
    if not file.content_type.startswith('image/'):
        raise HTTPException(status_code=400, detail="Le fichier doit être une image (JPG, PNG, etc.)")
    
    # Sauvegarder l'image temporairement
    safe_filename = f"temp_image_{file.filename}"
    temp_path = os.path.join(RAW_DIR, safe_filename)
    
    with open(temp_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)
    
    try:
        # Charger et redimensionner l'image
        from PIL import Image
        import torchvision.transforms as transforms
        
        image = Image.open(temp_path).convert('RGB')
        
        # Appliquer les transformations (224x224 + normalisation ImageNet)
        transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])
        
        image_tensor = transform(image).unsqueeze(0).to(device)
        image_tensor.requires_grad = True
        
        # Prédiction
        with torch.no_grad():
            output = model(image_tensor)
            score_real = output.item()
        
        # Générer la heatmap GradCAM
        heatmap_base64 = None
        try:
            heatmap = grad_cam.generate_heatmap(image_tensor)
            final_img = overlay_heatmap(temp_path, heatmap)
            if final_img is not None:
                _, buffer = cv2.imencode('.jpg', final_img)
                heatmap_base64 = base64.b64encode(buffer).decode('utf-8')
        except Exception as e:
            print(f"⚠️ Warning GradCAM: {e}")
        
        prob_fake = 1.0 - score_real
        
        # Sauvegarder en base de données
        save_scan_to_db(db, file.filename, prob_fake, prob_fake > 0.5, "High", "image")
        
        result = {
            "filename": file.filename,
            "fake_probability": round(prob_fake, 4),
            "is_fake": prob_fake > 0.5,
            "confidence_level": "High",
            "heatmap_base64": heatmap_base64
        }
        
        return result
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Erreur lors de l'analyse : {str(e)}")
    
    finally:
        # Nettoyage
        try:
            os.remove(temp_path)
        except:
            pass


# --- NOUVELLE ROUTE : HISTORIQUE ---
@router.get("/history")
def get_history(db: Session = Depends(get_db)):
    scans = db.query(ScanRecord).order_by(ScanRecord.timestamp.desc()).limit(20).all()
    return scans