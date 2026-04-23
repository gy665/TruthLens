# 👁️ TruthLens - Détection de Deepfakes Multimodale

![License](https://img.shields.io/badge/License-MIT-blue.svg)
![Python](https://img.shields.io/badge/Python-3.10-yellow)
![React](https://img.shields.io/badge/Frontend-React%20%2B%20Tailwind-blue)
![PyTorch](https://img.shields.io/badge/AI-PyTorch%20%2B%20EfficientNet-orange)

## 📝 Description du Projet
**TruthLens** est une solution complète de détection de vidéos falsifiées (Deepfakes) utilisant le Deep Learning.
Le projet vise à fournir un outil d'aide à la vérification journalistique en combinant **performance** (EfficientNet) et **explicabilité** (Grad-CAM).

Ce projet a été réalisé dans le cadre du module **Deep Learning - Terminale Data Science**.

### ✨ Fonctionnalités Clés
*   🚀 **Analyse Vidéo** : Extraction automatique des visages et prédictions frame par frame.
*   🧠 **Modèle SOTA** : Utilisation d'EfficientNet-B0 (Transfer Learning).
*   🔍 **Explicabilité (XAI)** : Visualisation des zones manipulées via **Grad-CAM** (Heatmaps).
*   💻 **Interface Moderne** : Dashboard interactif en React + Tailwind CSS.
*   🐳 **Déploiement** : Conteneurisation complète via Docker.

## 🛠️ Architecture Technique

### Backend (API)
*   **Framework** : FastAPI (Python)
*   **IA** : PyTorch, Torchvision, Timm
*   **Traitement Image** : OpenCV
*   **MLOps** : MLflow (Suivi des expériences)

### Frontend (UI)
*   **Framework** : React (Vite) + TypeScript
*   **Design** : Tailwind CSS
*   **Communication** : Axios


### Datasets (kaggle)

* https://www.kaggle.com/datasets/xhlulu/140k-real-and-fake-faces

## 🚀 Installation et Lancement

### Pré-requis
*   Python 3.10+
*   Node.js 18+
*   (Optionnel) Docker Desktop

### 1. Cloner le projet
```bash
git clone https://github.com/gy665/TruthLens.git
cd TruthLens



# lancer le backend

# Créer l'environnement virtuel
python -m venv venv
.\venv\Scripts\Activate  # Windows

# Installer les dépendances
pip install -r requirements.txt

# Lancer le serveur
uvicorn src.api.main:app --reload

# lancer le fronntend



cd frontend
npm install
npm run dev



# testes 

pytest tests/

## StarGAN v2 pre-trained integration

To enable true model-based face edit in `/api/v1/generate`, export a StarGAN v2 generator
checkpoint to TorchScript and place it in `models_saved`.

1) Clone StarGAN v2 locally
```bash
git clone https://github.com/clovaai/stargan-v2.git
```

2) Download a pre-trained generator checkpoint (`.pt` / `.pth`)

3) Export for TruthLens
```bash
python scripts/export_stargan_to_torchscript.py \
  --stargan-repo "C:\path\to\stargan-v2" \
  --checkpoint "C:\path\to\stargan_generator.pth" \
  --output "models_saved/stargan_v2_generator.ts"
```

4) Restart backend and verify startup log:
- `✅ StarGAN v2 charge: ...models_saved/stargan_v2_generator.ts`

If startup instead prints `⚠️ Poids StarGAN v2 absents...`, the file is missing or path is incorrect.
