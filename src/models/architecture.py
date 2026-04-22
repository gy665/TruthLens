import torch
import torch.nn as nn
import timm #pytorch image models
class DeepFakeDetector(nn.Module):
    def __init__(self, model_name='efficientnet_b0', pretrained=True):
        """
        Architecture basée sur EfficientNet.
        Args:
            model_name: Le nom du modèle backbone (ex: efficientnet_b0)
            pretrained: Si True, télécharge les poids entraînés sur ImageNet (Transfer Learning)
        """
        super(DeepFakeDetector, self).__init__()

        print(f"[INFO] Chargement du modele : {model_name}...")
        # cette partie conse sur l'optimisation du modele

        #num_classes=0 ebnleve la derniere couche de classification par defaut 
        self.backbone = timm.create_model(model_name, pretrained=pretrained, num_classes=0)
        #recuperer la taille de sortie du backbone

        n_inputs = self.backbone.num_features

        # ajouter la tete de classification 
        #Dropout en cas du sur-apprentissage
        self.dropout = nn.Dropout(0.3)
        #couche lineaare finale x feature -> seule sortie(score de claassifcation)
        self.classifier = nn.Linear(n_inputs, 1)
        #fonctioinn d'actvation pour avoir une probabibilté entre 0 et 1
        self.sigmoid = nn.Sigmoid()
        
    def forward(self, x):
        """
        Passe l'image à travers le réseau.
        """
        # extraaction  des caracteristiques
        features = self.backbone(x)
        # classification
        x = self.dropout(features)
        logits = self.classifier(x)
        probability = self.sigmoid(logits)

        return probability
    
#  test 
    
if __name__ == "__main__":

    print("[TEST] Test de l'architecture DeepFakeDetector...")
    # creation du modele
    model = DeepFakeDetector(pretrained=False) #test rapide pour gangne de temps ou lieu de telecharger les featurs
    #creation d'une fausse image 
    dummy_input =  torch.randn(2, 3, 224, 224)

    # passage dans de modele 

    output = model(dummy_input) 

    print(f"\n[OK] Succes ! Taille de sortie : {output.shape}")
    print(f"Valeurs prédites (Hasard) : \n{output.detach().numpy()}")
    print("\nLe modèle est prêt à être entraîné !")