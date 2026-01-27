import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import mlflow
import os
from src.models.architecture import DeepFakeDetector
from src.utils.config import MODELS_DIR


# Cela pointe vers TruthLens/data/raw/dataset_kaggle
CURRENT_DIR = os.getcwd()
DATA_DIR = os.path.join(CURRENT_DIR, "data", "raw", "dataset_kaggle")

EPOCHS = 5
BATCH_SIZE = 32
LEARNING_RATE = 0.001

def train_model():
    # 1. Configuration MLflow
    mlflow.set_experiment("DeepFake_Detection_EfficientNet")
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🚀 Démarrage de l'entraînement sur : {device}")
    print(f"📂 Recherche des données dans : {DATA_DIR}")

    # 2. Préparation des données
    train_transforms = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1), 
        transforms.ToTensor(),
        
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    
    val_transforms = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    # Vérification stricte avant de charger
    train_path = os.path.join(DATA_DIR, 'train')
    val_path = os.path.join(DATA_DIR, 'valid')

    if not os.path.exists(train_path):
        print(f"\n❌ ERREUR CRITIQUE : Le dossier n'existe pas !")
        print(f"Chemin cherché : {train_path}")
        print("👉 Avez-vous bien dézippé le dataset Kaggle dans 'data/raw/dataset_kaggle' ?")
        print("Structure attendue : data/raw/dataset_kaggle/train/real/...")
        return

    # Chargement
    train_data = datasets.ImageFolder(train_path, transform=train_transforms)
    val_data = datasets.ImageFolder(val_path, transform=val_transforms)

    train_loader = DataLoader(train_data, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_data, batch_size=BATCH_SIZE)

    print(f"📊 Données chargées avec succès : {len(train_data)} images.")

    # 3. Initialisation du modèle
    model = DeepFakeDetector(pretrained=True).to(device)
    criterion = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    # 4. Boucle d'entraînement
    with mlflow.start_run():
        mlflow.log_param("epochs", EPOCHS)
        mlflow.log_param("batch_size", BATCH_SIZE)
        
        for epoch in range(EPOCHS):
            model.train()
            running_loss = 0.0
            correct = 0
            total = 0

            print(f"\n🌀 Époque {epoch+1}/{EPOCHS} en cours...")
            
            # Boucle sur les lots (batches)
            batch_idx = 0
            for inputs, labels in train_loader:
                inputs, labels = inputs.to(device), labels.to(device).float().unsqueeze(1)

                optimizer.zero_grad()
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()

                running_loss += loss.item()
                predicted = (outputs > 0.5).float()
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
                
                # Petit log pour dire que ça avance tous les 10 batches
                if batch_idx % 10 == 0:
                    print(".", end="", flush=True)
                batch_idx += 1

            epoch_acc = correct / total
            epoch_loss = running_loss / len(train_loader)
            
            print(f"\n   Train Loss: {epoch_loss:.4f} | Acc: {epoch_acc:.4f}")
            mlflow.log_metric("train_loss", epoch_loss, step=epoch)
            mlflow.log_metric("train_acc", epoch_acc, step=epoch)

            # --- Validation ---
            model.eval()
            val_correct = 0
            val_total = 0
            
            with torch.no_grad():
                for inputs, labels in val_loader:
                    inputs, labels = inputs.to(device), labels.to(device).float().unsqueeze(1)
                    outputs = model(inputs)
                    predicted = (outputs > 0.5).float()
                    val_total += labels.size(0)
                    val_correct += (predicted == labels).sum().item()
            
            val_acc = val_correct / val_total
            print(f"   Val Acc: {val_acc:.4f}")
            mlflow.log_metric("val_acc", val_acc, step=epoch)

        # 5. Sauvegarde
        os.makedirs(MODELS_DIR, exist_ok=True)
        save_path = os.path.join(MODELS_DIR, "deepfake_model_v1.pth")
        torch.save(model.state_dict(), save_path)
        print(f"\n✅ Modèle entraîné sauvegardé : {save_path}")
        mlflow.pytorch.log_model(model, "model")

if __name__ == "__main__":
    train_model()