from src.data.preprocessing import extract_faces_from_video
import os

# Chemin vers votre vidéo test
video_input = "data/raw/test.mp4"
folder_output = "data/processed"

if os.path.exists(video_input):
    extract_faces_from_video(video_input, folder_output)
else:
    print(f"Pas de vidéo trouvée à {video_input}")