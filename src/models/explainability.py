# ici ou j'ai mis logique mathgematique pour ecouter les neurones

import torch
import torch.nn.functional as F
import cv2
import numpy as np


class GradCAM:
    def __init__(self, model, target_layer):
        """
        Outil pour visualiser les zones d'intérêt du modèle (Explainability).
        Args:
            model: Le modèle PyTorch entier
            target_layer: La couche spécifique (Convolution) qu'on veut écouter
        """
        self.model = model
        self.gradients = None
        self.activations = None


        # j'ai attacher des hooks sur la couche cible

        target_layer.register_forward_hook(self.save_activation)
        target_layer.register_full_backward_hook(self.save_gradient)
    def save_activation(self, module, input, output):
        self.activations = output


    def save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0]

    def generate_heatmap(self, input_tensor, class_idx=None):
        """
        Génère la heatmap pour une image donnée.
        """

        # prediction (forward pass)
        self.model.zero_grad()
        output = self.model(input_tensor)

        # caaalcul  l'importaance backward pass
        if class_idx is None:
            score = output[:, 0]
        else:
            score = output[:, class_idx]

        score.backward(retain_graph=True)

        # Calcule Grad-CAM 
        pooled_gradients = torch.mean(self.gradients, dim=[0, 2, 3])

        activations = self.activations.detach()


        for i in range(activations.shape[1]):
            activations[:, i, :, :] *= pooled_gradients[i]

        # Creation du heat map
        heatmap = torch.mean(activations, dim=1).squeeze()
        heatmap = F.relu(heatmap) # on garde que les valeurs positive
        if torch.max(heatmap) != 0:
            heatmap /= torch.max(heatmap)

        return heatmap.cpu().numpy()

            
        

def overlay_heatmap(original_img_path, heatmap, output_path = None):
    """
    Superpose la heatmap rouge sur l'image originale.
    """

    # lire l'image original

    img = cv2.imread(original_img_path)
    img = cv2.resize(img, (224, 224)) # doit etre le meme taaaille

    # redimensionner le heatmap

    heatmap = cv2.resize(heatmap, (224, 224))

    # colorisation ka heatmap 
    heatmap_colored = np.uint8(225 * heatmap)
    heatmap_colored = cv2.applyColorMap(heatmap_colored, cv2.COLORMAP_JET)

    # superposition

    superimposed_img = cv2.addWeighted(img, 0.6, heatmap_colored, 0.4, 0)


    if output_path:
        cv2.imwrite(output_path, superimposed_img)


    return superimposed_img


