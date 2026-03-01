import cv2
import mediapipe as mp
import numpy as np
import torch
import torch.nn as nn
import customtkinter as ctk
from tkinter import messagebox
from PIL import Image, ImageTk

# --- 1. UI THEME SETUP ---
ctk.set_appearance_mode("Dark")  
ctk.set_default_color_theme("blue")  

# --- 2. THE AI BRAIN ---
class SignLanguageModel(nn.Module):
    def __init__(self, num_classes):
        super(SignLanguageModel, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(63, 256),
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

# Load Model (with safe hardware mapping)
try:
    classes = np.load('classes.npy', allow_pickle=True)
except FileNotFoundError:
    print("ERROR: classes.npy missing. Make sure it's in the same folder!")
    exit()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = SignLanguageModel(len(classes)).to(device)
model.load_state_dict(torch.load('sign_model.pth', map_location=device))
model.eval()

# Init MediaPipe
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=False, max_num_hands=1, min_detection_confidence=0.7)
mp_draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)

# --- 3. THE APPLICATION CORE ---
app = ctk.CTk()
app.title("ASL Neural Translator")
app.geometry("1000x800")
app.minsize(900, 700)

# State Variables
current_sentence = ""
consecutive_frames = 0
last_predicted_letter = ""
is_translating = False

# ==========================================
# SCREEN 1: THE LANDING PAGE
# ==========================================
home_screen = ctk.CTkFrame(app, fg_color="transparent")

title_label = ctk.CTkLabel(home_screen, text="ASL Neural Translator", font=ctk.CTkFont(family="Segoe UI", size=48, weight="bold"))
title_label.pack(pady=(150, 10))

subtitle_label = ctk.CTkLabel(home_screen, text="Real-time sign language recognition powered by PyTorch.", font=ctk.CTkFont(family="Segoe UI", size=18), text_color="gray")
subtitle_label.pack(pady=(0, 50))

def start_app():
    global is_translating
    is_translating = True
    home_screen.pack_forget() 
    app_screen.pack(fill="both", expand=True) 
    update_frame() 

start_btn = ctk.CTkButton(home_screen, text="Start Signing", font=ctk.CTkFont(size=24, weight="bold"), corner_radius=32, width=250, height=65, command=start_app)
start_btn.pack(pady=20)

# ==========================================
# SCREEN 2: THE TRANSLATION DASHBOARD
# ==========================================
app_screen = ctk.CTkFrame(app, fg_color="transparent")

top_container = ctk.CTkFrame(app_screen, fg_color="transparent")
top_container.pack(pady=20, padx=40, fill="both", expand=True)

video_frame = ctk.CTkFrame(top_container, corner_radius=20, fg_color="#1e1e1e", border_width=2, border_color="#2b2b2b")
video_frame.pack(pady=10)

video_label = ctk.CTkLabel(video_frame, text="")
video_label.pack(pady=10, padx=10)

live_letter_label = ctk.CTkLabel(app_screen, text="Waiting for sign...", font=ctk.CTkFont(family="Segoe UI", size=26, weight="bold"), text_color="#1abc9c")
live_letter_label.pack(pady=(5, 15))

text_box = ctk.CTkTextbox(app_screen, height=120, font=ctk.CTkFont(family="Segoe UI", size=24), corner_radius=15, border_width=0, fg_color="#1e1e1e")
text_box.pack(padx=60, fill="x", pady=(0, 20))

def clear_text():
    global current_sentence
    current_sentence = ""
    text_box.delete("0.0", "end")

def save_text():
    sentence = text_box.get("0.0", "end").strip()
    if sentence:
        with open("translation.txt", "w") as f:
            f.write(sentence)
        messagebox.showinfo("Saved", "Text successfully saved to translation.txt!")

def quit_app():
    global is_translating
    is_translating = False
    cap.release()
    app.destroy()

control_bar = ctk.CTkFrame(app_screen, fg_color="transparent")
control_bar.pack(side="bottom", fill="x", pady=30)

btn_clear = ctk.CTkButton(control_bar, text="Clear text", fg_color="#e74c3c", hover_color="#c0392b", font=ctk.CTkFont(size=16, weight="bold"), corner_radius=20, height=45, command=clear_text)
btn_clear.pack(side="left", padx=(60, 10))

btn_save = ctk.CTkButton(control_bar, text="Save to File", font=ctk.CTkFont(size=16, weight="bold"), corner_radius=20, height=45, command=save_text)
btn_save.pack(side="left", padx=10)

btn_quit = ctk.CTkButton(control_bar, text="Quit Application", fg_color="transparent", border_width=2, border_color="#7f8c8d", hover_color="#34495e", text_color="white", font=ctk.CTkFont(size=16, weight="bold"), corner_radius=20, height=45, command=quit_app)
btn_quit.pack(side="right", padx=(10, 60))

# --- 4. THE LIVE VIDEO ENGINE ---
def update_frame():
    global consecutive_frames, last_predicted_letter, current_sentence, is_translating
    
    if not is_translating:
        return

    success, img = cap.read()
    if success:
        img = cv2.flip(img, 1)
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        results = hands.process(img_rgb)
        
        predicted_letter = ""
        confidence_val = 0
        
        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                mp_draw.draw_landmarks(img, hand_landmarks, mp_hands.HAND_CONNECTIONS,
                                       mp_draw.DrawingSpec(color=(0,255,0), thickness=2, circle_radius=2),
                                       mp_draw.DrawingSpec(color=(255,255,255), thickness=2))
                
                x_coords = [lm.x for lm in hand_landmarks.landmark]
                y_coords = [lm.y for lm in hand_landmarks.landmark]
                z_coords = [lm.z for lm in hand_landmarks.landmark]
                
                input_data = torch.tensor([x_coords + y_coords + z_coords], dtype=torch.float32).to(device)
                
                with torch.no_grad():
                    outputs = model(input_data)
                    probabilities = torch.nn.functional.softmax(outputs, dim=1)
                    confidence, predicted_idx = torch.max(probabilities, 1)
                    
                    confidence_val = confidence.item()
                    
                    if confidence_val > 0.70:
                        predicted_letter = classes[predicted_idx.item()]
        
        if predicted_letter:
            live_letter_label.configure(text=f"Translating: {predicted_letter} ({confidence_val*100:.1f}%)", text_color="#2ecc71")
            
            if predicted_letter == last_predicted_letter:
                consecutive_frames += 1
                if consecutive_frames == 15: 
                    if predicted_letter.lower() == 'space':
                        current_sentence += " "
                    elif predicted_letter.lower() == 'del':
                        current_sentence = current_sentence[:-1]
                    elif predicted_letter.lower() != 'nothing':
                        current_sentence += predicted_letter
                    
                    text_box.delete("0.0", "end")
                    text_box.insert("0.0", current_sentence)
            else:
                consecutive_frames = 0
                last_predicted_letter = predicted_letter
        else:
            live_letter_label.configure(text="Waiting for sign...", text_color="#7f8c8d")
            consecutive_frames = 0
            last_predicted_letter = ""

        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img_pil = Image.fromarray(img_rgb)
        img_tk = ctk.CTkImage(light_image=img_pil, dark_image=img_pil, size=(700, 450))
        
        video_label.configure(image=img_tk)

    app.after(15, update_frame)

home_screen.pack(fill="both", expand=True)
app.mainloop()