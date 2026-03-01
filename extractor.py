import cv2
import mediapipe as mp
import os
import csv

# 1. Initialize MediaPipe for STATIC IMAGES
mp_hands = mp.solutions.hands
# static_image_mode=True is critical for processing individual pictures
hands = mp_hands.Hands(static_image_mode=True, max_num_hands=1, min_detection_confidence=0.5)

# 2. Set your paths

dataset_path = 'd:/amd slingshot/ASL/asl_alphabet_train/train' 
csv_file = 'extracted_data.csv'

# 3. Create the CSV file and the 63-coordinate header
print("Initializing CSV file...")
with open(csv_file, mode='w', newline='') as f:
    writer = csv.writer(f)
    # Header: label, x0...x20, y0...y20, z0...z20
    header = ['label'] + [f'x{i}' for i in range(21)] + [f'y{i}' for i in range(21)] + [f'z{i}' for i in range(21)]
    writer.writerow(header)

# 4. Loop through the dataset
print(f"Scanning directory: {dataset_path}")
classes = os.listdir(dataset_path)
total_images_processed = 0
failed_detections = 0

with open(csv_file, mode='a', newline='') as f:
    writer = csv.writer(f)
    
    for label in classes:
        folder_path = os.path.join(dataset_path, label)
        
        # Skip if it's not a folder
        if not os.path.isdir(folder_path):
            continue
            
        print(f"Processing folder '{label}'...")
        images = os.listdir(folder_path)
        
        for img_name in images:
            img_path = os.path.join(folder_path, img_name)
            
            # Read the image
            img = cv2.imread(img_path)
            if img is None:
                continue
                
            # Convert BGR to RGB for MediaPipe
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            
            # Process the image
            results = hands.process(img_rgb)
            
            # If a hand is found, extract the 63 coordinates
            if results.multi_hand_landmarks:
                for hand_landmarks in results.multi_hand_landmarks:
                    x_coords = [lm.x for lm in hand_landmarks.landmark]
                    y_coords = [lm.y for lm in hand_landmarks.landmark]
                    z_coords = [lm.z for lm in hand_landmarks.landmark]
                    
                    # Combine label + 63 coordinates into one row
                    row = [label] + x_coords + y_coords + z_coords
                    writer.writerow(row)
                    total_images_processed += 1
            else:
                failed_detections += 1

print("\n--- EXTRACTION COMPLETE ---")
print(f"Successfully extracted coordinates from {total_images_processed} images.")
print(f"MediaPipe could not find a clear hand in {failed_detections} images.")
print(f"Dataset saved to: {csv_file}")

hands.close()