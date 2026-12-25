import cv2
import mediapipe as mp
import torch
import torch.nn as nn
import numpy as np

CLASSES = ["circle", "rectangle", "triangle", "star", "square", "crescent", "heart"]
MODEL_PATH = "models/shape_model.pth"
MAX_POINTS = 50

SMOOTHING_WINDOW = 5
MIN_DISTANCE = 0.005

class ShapeLSTM(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.lstm = nn.LSTM(input_size=2, hidden_size=64, num_layers=2, batch_first=True, dropout=0.3)
        self.fc = nn.Linear(64, num_classes)
    
    def forward(self, x):
        out, (h, c) = self.lstm(x)
        out = self.fc(out[:, -1, :])
        return out

model = ShapeLSTM(len(CLASSES))
model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
model.eval()

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)
mp_draw = mp.solutions.drawing_utils

def smooth_trajectory(points, window=SMOOTHING_WINDOW):
    if len(points) < window:
        return points
    points = np.array(points)
    smoothed = np.copy(points)
    for i in range(len(points)):
        start = max(0, i - window // 2)
        end = min(len(points), i + window // 2 + 1)
        smoothed[i] = points[start:end].mean(axis=0)
    return smoothed.tolist()

def filter_jitter(points, min_dist=MIN_DISTANCE):
    if len(points) < 2:
        return points
    filtered = [points[0]]
    for p in points[1:]:
        if np.linalg.norm(np.array(p) - np.array(filtered[-1])) > min_dist:
            filtered.append(p)
    return filtered

def resample_trajectory(points, num_points=MAX_POINTS):
    if len(points) < 2:
        return None
    points = np.array(points)
    diffs = np.diff(points, axis=0)
    dist = np.sqrt((diffs ** 2).sum(axis=1))
    cumulative = np.concatenate([[0], np.cumsum(dist)])
    total = cumulative[-1]
    if total == 0:
        return None
    new_dist = np.linspace(0, total, num_points)
    new_x = np.interp(new_dist, cumulative, points[:, 0])
    new_y = np.interp(new_dist, cumulative, points[:, 1])
    return np.stack([new_x, new_y], axis=1)

TEXT_MAP = {
    "circle": "CIRCLE",
    "rectangle": "RECTANGLE",
    "triangle": "TRIANGLE",
    "star": "STAR",
    "square": "SQUARE",
    "crescent": "CRESCENT MOON",
    "heart": "HEART ❤️",
}

cap = cv2.VideoCapture(0)
print("Realtime app started. SPACE=start, SPACE=stop & predict, Q=quit")

trajectory = []
recording = False
predicted_text = ""
predicted_conf = 0.0

while True:
    ret, frame = cap.read()
    if not ret:
        break
    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb)
    
    if results.multi_hand_landmarks:
        hand_landmarks = results.multi_hand_landmarks[0]
        mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
        if recording:
            tip = hand_landmarks.landmark[8]
            trajectory.append((tip.x, tip.y))
    
    if trajectory:
        smoothed = smooth_trajectory(trajectory)
        filtered = filter_jitter(smoothed)
        for i in range(1, len(filtered)):
            cv2.line(frame,
                     (int(filtered[i-1][0] * frame.shape[1]), int(filtered[i-1][1] * frame.shape[0])),
                     (int(filtered[i][0] * frame.shape[1]), int(filtered[i][1] * frame.shape[0])),
                     (0, 255, 0), 2)
    
    if predicted_text:
        cv2.putText(frame, f"Shape: {predicted_text} ({predicted_conf:.1f}%)", (10, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
    
    if recording:
        cv2.putText(frame, "Recording... SPACE=stop", (10, 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    else:
        cv2.putText(frame, "SPACE=start | Q=quit", (10, 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2)
    
    cv2.imshow("Shape Recognition", frame)
    
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    elif key == 32:
        if not recording:
            trajectory = []
            recording = True
            predicted_text = ""
        else:
            recording = False
            smoothed = smooth_trajectory(trajectory)
            filtered = filter_jitter(smoothed)
            resampled = resample_trajectory(filtered)
            if resampled is not None:
                x = torch.tensor(np.array([resampled]), dtype=torch.float32)
                with torch.no_grad():
                    out = model(x)
                    probs = torch.softmax(out, dim=1)
                    conf, idx = probs.max(dim=1)
                    shape = CLASSES[idx.item()]
                    predicted_text = TEXT_MAP.get(shape, shape)
                    predicted_conf = conf.item() * 100
                    print(f"Predicted: {shape} → {predicted_text} ({predicted_conf:.1f}%)")
            trajectory = []

cap.release()
cv2.destroyAllWindows()