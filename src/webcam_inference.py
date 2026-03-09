import sys  
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
import cv2
import torch
import numpy as np
from torchvision import transforms
from models.step5_cnn import Step5CNN
from src.smoothing import EmotionSmoother
# -----------------------
# CONFIG
# -----------------------
MODEL_PATH = "outputs/step5/model.pth"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

EMOTIONS = {
    0: "Angry",
    1: "Disgust",
    2: "Fear",
    3: "Happy",
    4: "Sad",
    5: "Surprise",
    6: "Neutral"
}

# -----------------------
# Load Model
# -----------------------
model = Step5CNN(num_classes=7).to(DEVICE)
model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
model.eval()

# -----------------------
# Image preprocessing
# -----------------------
transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.ToTensor()
])

# -----------------------
# Face detector
# -----------------------
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

# -----------------------
# Webcam
# -----------------------
cap = cv2.VideoCapture(0)
#📷
print("Press 'q' to quit")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(
        gray, scaleFactor=1.3, minNeighbors=5
    )

    for (x, y, w, h) in faces:
        face = gray[y:y+h, x:x+w]
        face = cv2.resize(face, (48, 48))

        face = transform(face)
        face = face.unsqueeze(0).to(DEVICE)

        with torch.no_grad():
            outputs = model(face)
            pred = torch.argmax(outputs, dim=1).item()

        label = EMOTIONS[pred]

        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
        cv2.putText(
            frame, label,
            (x, y-10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0, 255, 0),
            2
        )

    cv2.imshow("Emotion Recognition", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()