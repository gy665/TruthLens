from fastapi import APIRouter, UploadFile, File, HTTPException, Depends, Form
import shutil
import os
import torch
import numpy as np
import cv2
import base64
import yt_dlp
import glob
import httpx
from urllib.parse import quote
from pydantic import BaseModel
from fastapi.responses import FileResponse
from sqlalchemy.orm import Session # Pour la base de données

from src.utils.config import RAW_DIR, PROCESSED_DIR, MODELS_DIR
from src.data.preprocessing import extract_faces_from_video
from src.data.dataset import FaceDataset
from src.models.architecture import DeepFakeDetector
from src.models.explainability import GradCAM, overlay_heatmap
from torch.utils.data import DataLoader 
from src.api.database import get_db, ScanRecord # Import de la DB
from facenet_pytorch import MTCNN

class URLRequest(BaseModel):
    url: str

class HumanGenerationRequest(BaseModel):
    gender: str
    age_group: str
    skin_tone: str
    hair_style: str
    hair_color: str
    eye_color: str
    expression: str
    background: str = "studio lighting"

router = APIRouter()

# on charge le moidele ue seule fois au debut 
# on utlise le cuda de gpu plus robuste traitement horizonatle
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = DeepFakeDetector(pretrained=False).to(device)

# mettre le chemin
model_path = os.path.join(MODELS_DIR, "deepfake_model_v1.pth")

# charger les neurones entrainé
if os.path.exists(model_path):
    print(f"[INFO] Chargement du modele entraine depuis : {model_path}")
    # en cas du panne de gpu ou n'existe pas
    model.load_state_dict(torch.load(model_path, map_location=device))
else:
    print("[WARN] Modele entraine non trouve, utilisation du modele par defaut (moins fiable).")
    model = DeepFakeDetector(pretrained=True).to(device)

model.eval()

# setup GradCAM
# On cible la dernière couche de convolution d'EfficientNet
target_layer = model.backbone.conv_head
grad_cam = GradCAM(model, target_layer)
mtcnn_swap = MTCNN(keep_all=True, device=device)
stargan_model_path = os.path.join(MODELS_DIR, "stargan_v2_generator.ts")
stargan_generator = None
STARGAN_STYLE_DIM = 64
if os.path.exists(stargan_model_path):
    try:
        stargan_generator = torch.jit.load(stargan_model_path, map_location=device)
        stargan_generator.eval()
        print(f"[OK] StarGAN v2 charge: {stargan_model_path}")
    except Exception as e:
        print(f"[WARN] StarGAN v2 non charge ({e}). Fallback morphing actif.")
else:
    print("[WARN] Poids StarGAN v2 absents. Ajoutez models_saved/stargan_v2_generator.ts")


def _create_video_writer(output_path: str, fps: float, size: tuple[int, int]):
    """
    Creates a video writer with codec fallback for better compatibility.
    """
    codec_candidates = ("avc1", "mp4v")
    for codec in codec_candidates:
        writer = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*codec), fps, size)
        if writer.isOpened():
            return writer, codec
        writer.release()
    return None, None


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
            if i < len(dataset.face_paths):
                worst_img_path = dataset.face_paths[i]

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

# --- NOUVELLE ROUTE : HISTORIQUE ---
@router.get("/history")
def get_history(db: Session = Depends(get_db)):
    scans = db.query(ScanRecord).order_by(ScanRecord.timestamp.desc()).limit(20).all()
    return scans


@router.post("/generate-human")
async def generate_human_image(request: HumanGenerationRequest):
    """
    Génère un portrait humain réaliste à partir de caractéristiques choisies.
    """
    prompt = (
        "photorealistic portrait, ultra detailed, looking at camera, "
        f"{request.gender}, {request.age_group}, {request.skin_tone} skin tone, "
        f"{request.hair_style} hair, {request.hair_color} hair color, {request.eye_color} eyes, "
        f"{request.expression} expression, {request.background}, natural face proportions"
    )
    negative_prompt = (
        "blurry, low quality, extra fingers, extra limbs, malformed face, "
        "deformed anatomy, cartoon, anime, text, watermark, logo"
    )

    encoded_prompt = httpx.QueryParams(
        {
            "width": 768,
            "height": 768,
            "model": "flux",
            "seed": np.random.randint(1, 10_000_000),
            "nologo": "true",
            "enhance": "true",
            "negative": negative_prompt,
        }
    )
    image_url = f"https://image.pollinations.ai/prompt/{quote(prompt)}?{encoded_prompt}"

    try:
        async with httpx.AsyncClient(timeout=90.0) as client:
            response = await client.get(image_url)
            response.raise_for_status()
            image_base64 = base64.b64encode(response.content).decode("utf-8")
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Erreur de génération IA: {e}")

    return {
        "prompt": prompt,
        "image_base64": image_base64,
        "provider": "pollinations.ai"
    }


def _apply_radial_eye_warp(img: np.ndarray, center: tuple[int, int], radius: int, strength: float) -> np.ndarray:
    """
    Déforme localement la zone autour de l'oeil.
    strength > 0 agrandit, strength < 0 réduit.
    """
    h, w = img.shape[:2]
    cx, cy = center
    if radius <= 2:
        return img

    x0 = max(0, cx - radius)
    y0 = max(0, cy - radius)
    x1 = min(w, cx + radius)
    y1 = min(h, cy + radius)

    patch = img[y0:y1, x0:x1]
    if patch.size == 0:
        return img

    ph, pw = patch.shape[:2]
    yy, xx = np.mgrid[0:ph, 0:pw].astype(np.float32)
    rel_x = xx - (cx - x0)
    rel_y = yy - (cy - y0)
    dist = np.sqrt(rel_x * rel_x + rel_y * rel_y)
    mask = dist < radius

    scale = np.ones_like(dist, dtype=np.float32)
    scale[mask] = 1.0 - strength * (1.0 - dist[mask] / radius)
    scale = np.clip(scale, 0.45, 1.75)

    src_x = (rel_x * scale) + (cx - x0)
    src_y = (rel_y * scale) + (cy - y0)
    src_x = np.clip(src_x, 0, pw - 1).astype(np.float32)
    src_y = np.clip(src_y, 0, ph - 1).astype(np.float32)

    warped = cv2.remap(patch, src_x, src_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT101)
    out = img.copy()
    out[y0:y1, x0:x1] = warped
    return out


def _reshape_face_by_gender(face: np.ndarray, target_gender: str, landmarks: np.ndarray) -> np.ndarray:
    """
    Reshape géométrique du visage en se basant sur les landmarks MTCNN.
    """
    h, w = face.shape[:2]
    out = face.copy()

    # Landmarks MTCNN: [left_eye, right_eye, nose, mouth_left, mouth_right]
    left_eye = tuple(np.clip(landmarks[0].astype(int), [0, 0], [w - 1, h - 1]))
    right_eye = tuple(np.clip(landmarks[1].astype(int), [0, 0], [w - 1, h - 1]))

    eye_radius = max(8, int(0.1 * min(w, h)))
    if target_gender == "female":
        # Yeux un peu plus grands, visage plus doux.
        out = _apply_radial_eye_warp(out, left_eye, eye_radius, strength=0.22)
        out = _apply_radial_eye_warp(out, right_eye, eye_radius, strength=0.22)
    else:
        # Yeux légèrement plus petits, structure plus marquée.
        out = _apply_radial_eye_warp(out, left_eye, eye_radius, strength=-0.16)
        out = _apply_radial_eye_warp(out, right_eye, eye_radius, strength=-0.16)

    # Remodelage global: largeur différente entre haut et bas du visage.
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    xn = (xx / max(1.0, (w - 1))) * 2.0 - 1.0  # -1..1
    yn = yy / max(1.0, (h - 1))                # 0..1

    if target_gender == "female":
        # haut légèrement plus large, bas plus fin (effet jawline plus fine)
        scale_x = 1.0 + 0.08 * (0.45 - yn)
        scale_x = np.clip(scale_x, 0.88, 1.12)
    else:
        # bas plus large (jawline plus carrée)
        scale_x = 1.0 + 0.12 * (yn - 0.35)
        scale_x = np.clip(scale_x, 0.88, 1.2)

    src_x = ((xn / scale_x + 1.0) * 0.5) * (w - 1)
    src_y = yy
    src_x = np.clip(src_x, 0, w - 1).astype(np.float32)
    src_y = np.clip(src_y, 0, h - 1).astype(np.float32)
    out = cv2.remap(out, src_x, src_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT101)

    return out


def _apply_gender_swap_effect(frame: np.ndarray, target_gender: str):
    """
    Applique un effet visuel de masculinisation/feminisation sur les visages detectes.
    """
    processed = frame.copy()
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    boxes, probs, landmarks_list = mtcnn_swap.detect(rgb, landmarks=True)
    face_count = 0

    if boxes is None:
        boxes = []
        probs = []
        landmarks_list = []

    for box, prob, landmarks in zip(boxes, probs, landmarks_list):
        if prob is None or prob < 0.8:
            continue
        x1, y1, x2, y2 = box.astype(int)
        x1 = max(0, x1)
        y1 = max(0, y1)
        x2 = min(frame.shape[1], x2)
        y2 = min(frame.shape[0], y2)
        w = x2 - x1
        h = y2 - y1
        x = x1
        y = y1
        if w < 40 or h < 40:
            continue

        roi = processed[y:y+h, x:x+w]
        if roi.size == 0:
            continue
        face_count += 1
        local_landmarks = landmarks.copy()
        local_landmarks[:, 0] -= x
        local_landmarks[:, 1] -= y

        roi = _reshape_face_by_gender(roi, target_gender.lower(), local_landmarks)

        if target_gender.lower() == "female":
            # Feminisation renforcee: peau adoucie + teinte chaude + effet maquillage.
            softened = cv2.bilateralFilter(roi, 7, 40, 40)
            hsv = cv2.cvtColor(softened, cv2.COLOR_BGR2HSV).astype(np.float32)
            hsv[..., 1] = np.clip(hsv[..., 1] * 1.22, 0, 255)
            hsv[..., 2] = np.clip(hsv[..., 2] * 1.12, 0, 255)
            recolored = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
            pink_overlay = np.full_like(recolored, (24, 14, 44))
            roi_out = cv2.addWeighted(recolored, 0.82, pink_overlay, 0.18, 0)

            # "Rouge a levres" stylise sur la partie basse du visage.
            lip_y = int(h * 0.72)
            lip_h = max(6, int(h * 0.09))
            lip_center = (int(w * 0.5), lip_y)
            lip_axes = (max(12, int(w * 0.17)), lip_h)
            lip_overlay = roi_out.copy()
            cv2.ellipse(lip_overlay, lip_center, lip_axes, 0, 0, 360, (40, 35, 150), -1)
            roi_out = cv2.addWeighted(roi_out, 0.8, lip_overlay, 0.2, 0)
        else:
            # Masculinisation renforcee: contraste plus fort + barbe stylisee.
            hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV).astype(np.float32)
            hsv[..., 1] = np.clip(hsv[..., 1] * 0.72, 0, 255)
            desat = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
            contrasted = cv2.convertScaleAbs(desat, alpha=1.2, beta=-10)
            kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])
            roi_out = cv2.filter2D(contrasted, -1, kernel)

            # "Barbe" stylisee sur la partie inferieure du visage.
            beard_top = int(h * 0.58)
            beard_overlay = roi_out.copy()
            cv2.rectangle(
                beard_overlay,
                (int(w * 0.18), beard_top),
                (int(w * 0.82), int(h * 0.95)),
                (30, 30, 30),
                -1
            )
            roi_out = cv2.addWeighted(roi_out, 0.72, beard_overlay, 0.28, 0)

        processed[y:y+h, x:x+w] = roi_out

    # Fallback: si aucun visage detecte, appliquer un style global visible.
    if face_count == 0:
        if target_gender.lower() == "female":
            warm = np.full_like(processed, (28, 12, 42))
            processed = cv2.addWeighted(processed, 0.82, warm, 0.18, 0)
            processed = cv2.GaussianBlur(processed, (3, 3), 0)
        else:
            cool = np.full_like(processed, (20, 20, 20))
            processed = cv2.addWeighted(processed, 0.86, cool, 0.14, 0)
            processed = cv2.convertScaleAbs(processed, alpha=1.12, beta=-8)

    return processed, int(face_count)


def _run_stargan_on_face(face_bgr: np.ndarray, target_gender: str) -> np.ndarray:
    """
    Transforme un visage avec StarGAN v2 (si disponible), sinon fallback sur effet interne.
    """
    if stargan_generator is None:
        raise RuntimeError("StarGAN indisponible")

    face_rgb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)
    input_size = 256
    resized = cv2.resize(face_rgb, (input_size, input_size), interpolation=cv2.INTER_AREA)
    tensor = torch.from_numpy(resized).float().permute(2, 0, 1).unsqueeze(0) / 255.0
    tensor = (tensor * 2.0 - 1.0).to(device)
    # StarGAN generator expects a style code. We use deterministic style seeds per target domain.
    style_seed = 13 if target_gender.lower() == "female" else 29
    style_rng = torch.Generator(device=device)
    style_rng.manual_seed(style_seed)
    style_code = torch.randn((1, STARGAN_STYLE_DIM), generator=style_rng, device=device)

    with torch.inference_mode():
        output = stargan_generator(tensor, style_code)

    if isinstance(output, (list, tuple)):
        output = output[0]
    if isinstance(output, dict):
        tensor_candidates = [v for v in output.values() if torch.is_tensor(v)]
        if not tensor_candidates:
            raise RuntimeError("Sortie StarGAN invalide")
        output = tensor_candidates[0]
    if not torch.is_tensor(output):
        raise RuntimeError("Sortie StarGAN non tensor")

    output = output.detach().float().cpu().squeeze(0)
    if output.ndim != 3:
        raise RuntimeError("Shape StarGAN invalide")
    output = output.clamp(-1.0, 1.0)
    output = ((output + 1.0) / 2.0 * 255.0).permute(1, 2, 0).numpy().astype(np.uint8)
    output = cv2.cvtColor(output, cv2.COLOR_RGB2BGR)
    output = cv2.resize(output, (face_bgr.shape[1], face_bgr.shape[0]), interpolation=cv2.INTER_CUBIC)
    return output


def _apply_stargan_gender_swap_to_frame(frame: np.ndarray, target_gender: str):
    """
    Pipeline frame -> detect faces -> StarGAN per face -> paste back.
    """
    processed = frame.copy()
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    boxes, probs = mtcnn_swap.detect(rgb)
    faces_detected = 0
    faces_transformed = 0
    used_fallback = False

    if boxes is None:
        boxes = []
        probs = []

    for box, prob in zip(boxes, probs):
        if prob is None or prob < 0.8:
            continue

        x1, y1, x2, y2 = box.astype(int)
        x1 = max(0, x1)
        y1 = max(0, y1)
        x2 = min(processed.shape[1], x2)
        y2 = min(processed.shape[0], y2)
        if x2 <= x1 or y2 <= y1:
            continue

        roi = processed[y1:y2, x1:x2]
        if roi.size == 0:
            continue
        faces_detected += 1

        try:
            transformed = _run_stargan_on_face(roi, target_gender)
            blended = cv2.addWeighted(roi, 0.18, transformed, 0.82, 0)
            processed[y1:y2, x1:x2] = blended
            faces_transformed += 1
        except Exception:
            used_fallback = True

    # Fallback global si StarGAN absent/incompatible pour ce runtime.
    if faces_detected == 0 or faces_transformed == 0:
        processed, fallback_faces = _apply_gender_swap_effect(frame, target_gender)
        if fallback_faces > 0:
            faces_detected = max(faces_detected, fallback_faces)
            faces_transformed = max(faces_transformed, fallback_faces)
        used_fallback = True

    return processed, int(faces_detected), int(faces_transformed), used_fallback


@router.post("/gender-swap-video")
async def gender_swap_video(file: UploadFile = File(...), target_gender: str = Form("female")):
    """
    Applique un filtre de genre sur une video (mode demo sans reenactment 3D).
    """
    if target_gender.lower() not in {"female", "male"}:
        raise HTTPException(status_code=400, detail="target_gender doit etre 'female' ou 'male'.")

    os.makedirs(RAW_DIR, exist_ok=True)
    swapped_dir = os.path.join(PROCESSED_DIR, "swapped_videos")
    os.makedirs(swapped_dir, exist_ok=True)

    temp_input = os.path.join(RAW_DIR, f"swap_input_{file.filename}")
    with open(temp_input, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    cap = cv2.VideoCapture(temp_input)
    if not cap.isOpened():
        try:
            os.remove(temp_input)
        except Exception:
            pass
        raise HTTPException(status_code=400, detail="Impossible de lire la video.")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0

    output_filename = f"swapped_{target_gender.lower()}_{os.path.splitext(file.filename)[0]}.mp4"
    output_path = os.path.join(swapped_dir, output_filename)

    writer, used_codec = _create_video_writer(output_path, fps, (width, height))
    if writer is None:
        cap.release()
        try:
            os.remove(temp_input)
        except Exception:
            pass
        raise HTTPException(status_code=500, detail="Impossible de creer la video de sortie.")

    processed_frames = 0
    faces_detected_total = 0
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            swapped_frame, faces_in_frame = _apply_gender_swap_effect(frame, target_gender)
            writer.write(swapped_frame)
            processed_frames += 1
            faces_detected_total += faces_in_frame
    finally:
        cap.release()
        writer.release()
        try:
            os.remove(temp_input)
        except Exception:
            pass

    if processed_frames == 0:
        try:
            os.remove(output_path)
        except Exception:
            pass
        raise HTTPException(status_code=400, detail="La video est vide ou invalide.")

    return {
        "message": "Gender swap applique avec succes.",
        "target_gender": target_gender.lower(),
        "frames_processed": processed_frames,
        "faces_detected_total": faces_detected_total,
        "engine": "mtcnn_landmark_morph_v2",
        "video_codec": used_codec,
        "output_video_url": f"/api/v1/download-swapped/{output_filename}",
        "output_filename": output_filename
    }


@router.get("/download-swapped/{filename}")
async def download_swapped_video(filename: str):
    swapped_dir = os.path.join(PROCESSED_DIR, "swapped_videos")
    filepath = os.path.join(swapped_dir, filename)
    if not os.path.exists(filepath):
        raise HTTPException(status_code=404, detail="Video non trouvee.")
    return FileResponse(filepath, media_type="video/mp4", filename=filename)


@router.post("/generate")
async def generate_video_gender_swap(file: UploadFile = File(...), target_gender: str = Form("female")):
    """
    Pipeline complet:
    video -> frames -> MTCNN -> StarGAN v2 par visage -> recollage -> reconstruction mp4 (sans audio).
    """
    if target_gender.lower() not in {"female", "male"}:
        raise HTTPException(status_code=400, detail="target_gender doit etre 'female' ou 'male'.")

    os.makedirs(RAW_DIR, exist_ok=True)
    generated_dir = os.path.join(PROCESSED_DIR, "generated_videos")
    os.makedirs(generated_dir, exist_ok=True)

    temp_input = os.path.join(RAW_DIR, f"generate_input_{file.filename}")
    with open(temp_input, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    cap = cv2.VideoCapture(temp_input)
    if not cap.isOpened():
        try:
            os.remove(temp_input)
        except Exception:
            pass
        raise HTTPException(status_code=400, detail="Impossible de lire la video.")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    if width <= 0 or height <= 0:
        cap.release()
        try:
            os.remove(temp_input)
        except Exception:
            pass
        raise HTTPException(status_code=400, detail="Metadonnees video invalides.")

    output_filename = f"generated_{target_gender.lower()}_{os.path.splitext(file.filename)[0]}.mp4"
    output_path = os.path.join(generated_dir, output_filename)
    writer, used_codec = _create_video_writer(output_path, fps, (width, height))
    if writer is None:
        cap.release()
        try:
            os.remove(temp_input)
        except Exception:
            pass
        raise HTTPException(status_code=500, detail="Impossible de creer la video de sortie.")

    frames_processed = 0
    faces_detected_total = 0
    faces_transformed_total = 0
    used_fallback = False
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            out_frame, faces_found, faces_done, frame_fallback = _apply_stargan_gender_swap_to_frame(
                frame, target_gender
            )
            writer.write(out_frame)
            frames_processed += 1
            faces_detected_total += faces_found
            faces_transformed_total += faces_done
            used_fallback = used_fallback or frame_fallback
    finally:
        cap.release()
        writer.release()
        try:
            os.remove(temp_input)
        except Exception:
            pass

    if frames_processed == 0:
        try:
            os.remove(output_path)
        except Exception:
            pass
        raise HTTPException(status_code=400, detail="La video est vide ou invalide.")

    engine = "stargan_v2_frame_pipeline"
    if used_fallback:
        engine += "+fallback"
    warnings = []
    if stargan_generator is None:
        warnings.append("stargan_weights_missing_using_fallback")
    if faces_detected_total == 0:
        warnings.append("no_faces_detected_in_video")
    elif faces_transformed_total == 0:
        warnings.append("faces_detected_but_not_transformed")

    return {
        "message": "Generation video terminee.",
        "target_gender": target_gender.lower(),
        "frames_processed": frames_processed,
        "faces_detected_total": faces_detected_total,
        "faces_transformed_total": faces_transformed_total,
        "engine": engine,
        "video_codec": used_codec,
        "warnings": warnings,
        "output_video_url": f"/api/v1/download-generated/{output_filename}",
        "output_filename": output_filename
    }


@router.get("/download-generated/{filename}")
async def download_generated_video(filename: str):
    generated_dir = os.path.join(PROCESSED_DIR, "generated_videos")
    filepath = os.path.join(generated_dir, filename)
    if not os.path.exists(filepath):
        raise HTTPException(status_code=404, detail="Video generee non trouvee.")
    return FileResponse(filepath, media_type="video/mp4", filename=filename)