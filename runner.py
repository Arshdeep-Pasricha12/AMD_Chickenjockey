import cv2
import mediapipe as mp
import numpy as np
import torch
import torch.nn as nn

# 1. Match the exact architecture from your new training script
class SignLanguageModel(nn.Module):
    def __init__(self, num_classes):
        super(SignLanguageModel, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(63, 256),  # 63 inputs for X, Y, Z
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

# 2. Load the  classes and model weights
print("Booting up the trained model...")
try:
    classes = np.load('classes.npy', allow_pickle=True)
except FileNotFoundError:
    print("ERROR: Could not find 'classes.npy'. Make sure it's in the same folder!")
    exit()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = SignLanguageModel(len(classes)).to(device)

try:
    model.load_state_dict(torch.load('sign_model.pth'))
    print("Brain weights loaded successfully!")
except FileNotFoundError:
    print("ERROR: Could not find 'sign_model.pth'.")
    exit()

model.eval() # Lock the brain into evaluation/prediction mode

# 3. Initialize MediaPipe
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=False, max_num_hands=1, min_detection_confidence=0.7)
mp_draw = mp.solutions.drawing_utils

# 4. Open Webcam
cap = cv2.VideoCapture(0)
print("Webcam active! Let's see some signs.")

with torch.no_grad(): 
    while True:
        success, img = cap.read()
        if not success:
            break
            
        img = cv2.flip(img, 1)
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        results = hands.process(img_rgb)
        
        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                mp_draw.draw_landmarks(img, hand_landmarks, mp_hands.HAND_CONNECTIONS)
                
                # Extract X, Y, and Z coordinates
                x_coords = [lm.x for lm in hand_landmarks.landmark]
                y_coords = [lm.y for lm in hand_landmarks.landmark]
                z_coords = [lm.z for lm in hand_landmarks.landmark]
                
                # Format exactly how the data was extracted
                input_data = torch.tensor([x_coords + y_coords + z_coords], dtype=torch.float32).to(device)
                
                # Predict
                outputs = model(input_data)
                probabilities = torch.nn.functional.softmax(outputs, dim=1)
                confidence, predicted_idx = torch.max(probabilities, 1)
                
                confidence_val = confidence.item()
                predicted_letter = classes[predicted_idx.item()]
                
                # Output to terminal for debugging
                # print(f"Seeing: {predicted_letter} | Confidence: {confidence_val*100:.1f}%")
                
                # Display on screen if confidence is decent
                if confidence_val > 0.50:
                    color = (0, 255, 0) if confidence_val > 0.85 else (0, 255, 255)
                    
                    # Draw a nice background box for the text
                    cv2.rectangle(img, (40, 40), (250, 100), (0, 0, 0), cv2.FILLED)
                    cv2.putText(img, f'{predicted_letter} ({confidence_val*100:.1f}%)', 
                                (50, 85), cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 3)

        cv2.imshow("Professional ASL Translator", img)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()