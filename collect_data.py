import cv2
import mediapipe as mp
import csv
import os
import numpy as np

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)
mp_draw = mp.solutions.drawing_utils

DATA_FILE = "data/trajectories.csv"
os.makedirs("data", exist_ok=True)

# Sirf weak classes — naye shapes
CLASSES = ["star", "square", "crescent", "heart"]
SAMPLES_PER_CLASS = 30
MAX_POINTS = 50

# Smoothing parameters
SMOOTHING_WINDOW = 5
MIN_DISTANCE = 0.005

if not os.path.exists(DATA_FILE):
    with open(DATA_FILE, "w", newline="") as f:
        writer = csv.writer(f)
        header = ["label"] + [f"{axis}{i}" for i in range(MAX_POINTS) for axis in ["x", "y"]]
        writer.writerow(header)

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

cap = cv2.VideoCapture(0)
print("Camera ready. Sirf naye shapes ke liye data collect hoga.")

for cls in CLASSES:
    print(f"\n=== Class: {cls} ===")
    collected = 0
    while collected < SAMPLES_PER_CLASS:
        # Wait for SPACE
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands.process(rgb)
            if results.multi_hand_landmarks:
                for hl in results.multi_hand_landmarks:
                    mp_draw.draw_landmarks(frame, hl, mp_hands.HAND_CONNECTIONS)
                cv2.putText(frame, "HAND DETECTED", (10, 70),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            else:
                cv2.putText(frame, "NO HAND", (10, 70),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            cv2.putText(frame, f"Class: {cls} | SPACE=start | {collected}/{SAMPLES_PER_CLASS}",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.imshow("Collect", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == 32:
                break
            elif key == 27:
                cap.release()
                cv2.destroyAllWindows()
                exit()
        
        # Record trajectory
        raw_trajectory = []
        recording = True
        while recording:
            ret, frame = cap.read()
            if not ret:
                break
            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands.process(rgb)
            
            if results.multi_hand_landmarks:
                hand_landmarks = results.multi_hand_landmarks[0]
                mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
                tip = hand_landmarks.landmark[8]
                raw_trajectory.append((tip.x, tip.y))
                
                smoothed = smooth_trajectory(raw_trajectory)
                filtered = filter_jitter(smoothed)
                for i in range(1, len(filtered)):
                    cv2.line(frame,
                             (int(filtered[i-1][0] * frame.shape[1]), int(filtered[i-1][1] * frame.shape[0])),
                             (int(filtered[i][0] * frame.shape[1]), int(filtered[i][1] * frame.shape[0])),
                             (0, 255, 0), 2)
            
            cv2.putText(frame, f"Recording {cls}... SPACE=stop", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            cv2.imshow("Collect", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == 32:
                recording = False
            elif key == 27:
                recording = False
        
        smoothed = smooth_trajectory(raw_trajectory)
        filtered = filter_jitter(smoothed)
        resampled = resample_trajectory(filtered)
        
        if resampled is not None:
            flat = resampled.flatten().tolist()
            with open(DATA_FILE, "a", newline="") as f:
                writer = csv.writer(f)
                writer.writerow([cls] + flat)
            collected += 1
            print(f"  Saved {collected}/{SAMPLES_PER_CLASS}")
        else:
            print("  Trajectory too short — dobara try karo")

cap.release()
cv2.destroyAllWindows()
print("Data collection complete!")