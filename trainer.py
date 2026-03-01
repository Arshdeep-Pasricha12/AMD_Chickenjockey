import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

# 1. Load the Massive Dataset
print("Loading dataset into memory...")
# Drop any corrupted rows where MediaPipe might have failed to write properly
df = pd.read_csv('extracted_data.csv').dropna()

# Separate features (the 63 coordinates) and labels (the letters)
X = df.drop('label', axis=1).values.astype(np.float32)
y_raw = df['label'].values

# Encode the letters into numbers
encoder = LabelEncoder()
y = encoder.fit_transform(y_raw).astype(np.int64)

# Save the classes so the webcam script knows what to predict!
# Saving as classes.npy to keep things organized
np.save('classes.npy', encoder.classes_)
num_classes = len(encoder.classes_)
print(f"Found {num_classes} unique signs: {encoder.classes_}")

# Split data (90% for training, 10% for testing)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.1, random_state=42)

# Convert to PyTorch Tensors
train_dataset = TensorDataset(torch.tensor(X_train), torch.tensor(y_train))
# We can use a large batch size like 128 or 256 because your GPU has plenty of VRAM
train_loader = DataLoader(train_dataset, batch_size=256, shuffle=True)

# 2. Build the Neural Network (63 Inputs!)
class SignLanguageModel(nn.Module):
    def __init__(self, num_classes):
        super(SignLanguageModel, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(63, 256),  # Wider first layer for complex data
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, num_classes)
        )

    def forward(self, x):
        return self.net(x)

# Push to GPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Training on device: {device}")

model = SignLanguageModel(num_classes).to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# 3. Train the Model
print("Initiating GPU Training Sequence...")
epochs = 50
for epoch in range(epochs):
    model.train()
    total_loss = 0
    correct = 0
    total = 0
    
    for batch_X, batch_y in train_loader:
        batch_X, batch_y = batch_X.to(device), batch_y.to(device)
        
        optimizer.zero_grad()
        outputs = model(batch_X)
        loss = criterion(outputs, batch_y)
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        
        # Calculate training accuracy
        _, predicted = torch.max(outputs.data, 1)
        total += batch_y.size(0)
        correct += (predicted == batch_y).sum().item()
        
    accuracy = 100 * correct / total
    print(f"Epoch [{epoch+1}/{epochs}], Loss: {total_loss/len(train_loader):.4f}, Accuracy: {accuracy:.2f}%")

# 4. Save the Model
torch.save(model.state_dict(), 'sign_model.pth')
print("\n--- TRAINING COMPLETE ---")
print("Model saved as 'sign_model.pth'!")