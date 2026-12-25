import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import csv
import os

DATA_FILE = "data/trajectories.csv"
CLASSES = ["circle", "rectangle", "triangle", "star", "square", "crescent", "heart"]
class_to_idx = {c: i for i, c in enumerate(CLASSES)}
MAX_POINTS = 50

X, y = [], []
with open(DATA_FILE, "r") as f:
    reader = csv.reader(f)
    header = next(reader)
    for row in reader:
        label = row[0]
        if label not in class_to_idx:
            continue  # skip unknown labels
        features = [float(v) for v in row[1:]]
        traj = np.array(features).reshape(MAX_POINTS, 2)
        X.append(traj)
        y.append(class_to_idx[label])

X = np.array(X, dtype=np.float32)
y = np.array(y, dtype=np.int64)

print(f"Loaded {len(X)} samples, {len(CLASSES)} classes")

# Class distribution
from collections import Counter
counts = Counter(y)
for i, c in enumerate(CLASSES):
    print(f"  {c}: {counts[i]} samples")

indices = np.random.permutation(len(X))
split = int(0.8 * len(X))
train_idx, test_idx = indices[:split], indices[split:]

X_train, y_train = X[train_idx], y[train_idx]
X_test, y_test = X[test_idx], y[test_idx]

train_ds = TensorDataset(torch.tensor(X_train), torch.tensor(y_train))
test_ds = TensorDataset(torch.tensor(X_test), torch.tensor(y_test))
train_loader = DataLoader(train_ds, batch_size=16, shuffle=True)
test_loader = DataLoader(test_ds, batch_size=16)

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
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

EPOCHS = 40
for epoch in range(EPOCHS):
    model.train()
    total_loss = 0
    for batch_x, batch_y in train_loader:
        optimizer.zero_grad()
        out = model(batch_x)
        loss = criterion(out, batch_y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for batch_x, batch_y in test_loader:
            out = model(batch_x)
            pred = out.argmax(dim=1)
            correct += (pred == batch_y).sum().item()
            total += batch_y.size(0)
    
    acc = 100 * correct / total
    if (epoch + 1) % 5 == 0 or epoch == 0:
        print(f"Epoch {epoch+1}/{EPOCHS} | Loss: {total_loss/len(train_loader):.4f} | Test Acc: {acc:.1f}%")

os.makedirs("models", exist_ok=True)
torch.save(model.state_dict(), "models/shape_model.pth")
print("Model saved to models/shape_model.pth")