# -*- coding: utf-8 -*-

import cv2
import numpy as np
import tensorflow as tf
from tkinter import *
from PIL import Image, ImageTk
import pyttsx3
import time
import mediapipe as mp

import os

# Get the directory of the current script
script_dir = os.path.dirname(os.path.abspath(__file__))

# Load the pretrained model
model_path = os.path.join(script_dir, "asl_cnn_model_finetuned.keras")
if not os.path.exists(model_path):
    print(f"Warning: Model file not found at {model_path}. Trying root directory.")
    model_path = "asl_cnn_model_finetuned.keras"

model = tf.keras.models.load_model(model_path)

# Define label mappings
class_names = ["A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L", "M", "N", "O", "P", "Q", "R", "S", "T", "U", "V", "W", "X",
               "Y", "Z", "del", "nothing", "space"]

# Initialize Text-to-Speech engine
engine = pyttsx3.init()

# Initialize global variables
detected_letter = ""
sentence = ""
last_detection_time = 0  # For detection interval

# Custom hand detector class
# Custom hand detector class
class handDetector():
    def __init__(self, mode=False, maxHands=1, modComplexity=1, detectionCon=0.9, trackCon=0.9):
        # Using new Tasks API because solutions is broken on Python 3.11 Windows
        self.mp_vision = mp.tasks.vision
        self.BaseOptions = mp.tasks.BaseOptions
        self.HandLandmarker = self.mp_vision.HandLandmarker
        self.HandLandmarkerOptions = self.mp_vision.HandLandmarkerOptions
        self.VisionRunningMode = self.mp_vision.RunningMode

        # Determine path to task file (downloaded to current dir)
        import os
        model_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hand_landmarker.task")
        
        options = self.HandLandmarkerOptions(
            base_options=self.BaseOptions(model_asset_path=model_path),
            running_mode=self.VisionRunningMode.IMAGE, # Using IMAGE mode for simplicity in loop
            num_hands=maxHands,
            min_hand_detection_confidence=detectionCon,
            min_hand_presence_confidence=trackCon,
            min_tracking_confidence=trackCon)
        
        self.landmarker = self.HandLandmarker.create_from_options(options)
        self.mpDraw = mp.solutions.drawing_utils if hasattr(mp, 'solutions') else None # Fallback if missing
        self.results = None

    def findHands(self, img, draw=True):
        # Convert to RGB (MediaPipe requires RGB)
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=img_rgb)
        
        # Detect
        self.results = self.landmarker.detect(mp_image)
        
        # Results have .hand_landmarks which is list of list of NormalizedLandmark
        if self.results.hand_landmarks:
             # Draw functionality is complex without mp.solutions.drawing_utils
             # We will implement custom drawing or skip if module missing
             if draw and self.mpDraw:
                 # We need to convert NormalizedLandmark to something mpDraw accepts or draw manually
                 # But mpDraw likely missing too.
                 # Let's draw manually using OpenCV for robustness
                 for hand_landmarks in self.results.hand_landmarks:
                      for lm in hand_landmarks:
                           h, w, c = img.shape
                           cx, cy = int(lm.x * w), int(lm.y * h)
                           cv2.circle(img, (cx, cy), 5, (255, 0, 255), cv2.FILLED)

        return img

    def findPosition(self, img, handNo=0, draw=True):
        lmList = []
        if self.results and self.results.hand_landmarks:
            if handNo < len(self.results.hand_landmarks):
                my_hand = self.results.hand_landmarks[handNo]
                for id, lm in enumerate(my_hand):
                    h, w, c = img.shape
                    cx, cy = int(lm.x * w), int(lm.y * h)
                    lmList.append([id, cx, cy])
                    if draw:
                         cv2.circle(img, (cx, cy), 5, (255, 0, 0), cv2.FILLED)
        return lmList


# Function to preprocess the detected hand
def preprocess_hand(image, bbox):
    xmin, ymin, xmax, ymax = bbox
    hand_img = image[ymin:ymax, xmin:xmax]
    if hand_img.size == 0:
        return None
    hand_img = cv2.resize(hand_img, (64, 64))  # Resize to model input size
    hand_img = cv2.cvtColor(hand_img, cv2.COLOR_BGR2RGB)  # Convert to RGB
    hand_img = hand_img / 255.0  # Normalize
    hand_img = np.expand_dims(hand_img, axis=0)  # Add batch dimension
    return hand_img


# Function to predict the gesture
def predict_gesture(image, bbox):
    hand_img = preprocess_hand(image, bbox)
    if hand_img is None:
        return None, 0.0
    prediction = model.predict(hand_img, verbose=0)
    confidence = np.max(prediction)
    predicted_label_idx = np.argmax(prediction)
    if confidence > 0.4:  # Lowered threshold slightly to debug
        return class_names[predicted_label_idx], confidence
    return None, confidence


# Function to update the detected letter and sentence
def update_text(letter, confidence):
    global detected_letter, sentence
    if letter == "space":
        sentence += " "
    elif letter:
        sentence += letter
    detected_letter = letter
    detected_letter_label.config(text=f"DETECTED LETTER: {detected_letter} ({confidence:.2%})")
    sentence_label.config(text=f"SENTENCE: {sentence}")


# Function to reset the sentence
def reset_text():
    global detected_letter, sentence
    detected_letter = ""
    sentence = ""
    detected_letter_label.config(text="DETECTED LETTER: ")
    sentence_label.config(text="SENTENCE: ")


# Function to convert the sentence to speech and clear it
def speech_to_text():
    global sentence
    if sentence.strip():
        engine.say(sentence.strip())
        engine.runAndWait()
    reset_text()

# Function to add space to the sentence
def add_space():
    global sentence
    sentence += " "
    sentence_label.config(text=f"SENTENCE: {sentence}")

# Function to delete the last character from the sentence
def delete_last():
    global sentence
    sentence = sentence[:-1]
    sentence_label.config(text=f"SENTENCE: {sentence}")

# Webcam feed and Mediapipe processing
def video_loop():
    global detected_letter, last_detection_time
    ret, frame = cap.read()
    if not ret:
        print("Error: Failed to read frame from camera.")
        root.after(100, video_loop) # Retry slowly instead of exiting
        return
    frame = cv2.flip(frame, 1)

    # Detect hands
    img = detector.findHands(frame, draw=True)
    lm_list = detector.findPosition(frame)

    if lm_list:
        xmin = min([lm[1] for lm in lm_list])
        ymin = min([lm[2] for lm in lm_list])
        xmax = max([lm[1] for lm in lm_list])
        ymax = max([lm[2] for lm in lm_list])

        bbox = (xmin - 20, ymin - 20, xmax + 20, ymax + 20)  # Add padding
        bbox = tuple(max(0, v) for v in bbox)  # Ensure bbox stays in frame

        cv2.rectangle(frame, (bbox[0], bbox[1]), (bbox[2], bbox[3]), (0, 255, 0), 2)

        if time.time() - last_detection_time > 1:
            letter, confidence = predict_gesture(frame, bbox)
            if letter:
                update_text(letter, confidence)
                last_detection_time = time.time()

    img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    img = Image.fromarray(img)
    imgtk = ImageTk.PhotoImage(image=img)
    video_label.imgtk = imgtk
    video_label.configure(image=imgtk)
    root.after(10, video_loop)


# GUI setup
root = Tk()
root.title("SignBridge - ASL Recognition")
root.geometry("1400x900")
root.configure(bg="#2d2d2d")

# Style configuration
STYLE_BG = "#2d2d2d"
STYLE_FG = "#ffffff"
STYLE_ACCENT = "#4a90e2"
FONT_MAIN = ("Segoe UI", 14)
FONT_HEADER = ("Segoe UI", 24, "bold")
FONT_LARGE = ("Segoe UI", 48, "bold")

# Main Layout
main_container = Frame(root, bg=STYLE_BG)
main_container.pack(fill=BOTH, expand=True, padx=20, pady=20)

# Left Panel - Video
left_panel = Frame(main_container, bg="black", bd=2, relief="sunken")
left_panel.pack(side=LEFT, fill=BOTH, expand=True, padx=(0, 20))

video_label = Label(left_panel, bg="black")
video_label.pack(fill=BOTH, expand=True)

# Right Panel - Controls & Info
right_panel = Frame(main_container, bg=STYLE_BG, width=400)
right_panel.pack(side=RIGHT, fill=Y, padx=10)

# App Title
title_label = Label(right_panel, text="SignBridge", font=("Segoe UI", 32, "bold"), bg=STYLE_BG, fg=STYLE_ACCENT)
title_label.pack(pady=(0, 20), anchor="w")

# Reference Image (Smaller and styled)
asl_image_path = os.path.join(script_dir, "American-Sign-Language-alphabet.jpg")
if os.path.exists(asl_image_path):
    img = Image.open(asl_image_path)
    img = img.resize((350, 220), Image.LANCZOS) # Smaller fit
    img_display = ImageTk.PhotoImage(img)
    image_label = Label(right_panel, image=img_display, bg="#333333", bd=1, relief="solid")
    image_label.pack(pady=10)
else:
    image_label = Label(right_panel, text="Ref Image Missing", bg=STYLE_BG, fg="gray")
    image_label.pack(pady=10)

# Detection Output
output_frame = LabelFrame(right_panel, text="Recognition", font=FONT_MAIN, bg=STYLE_BG, fg="gray", bd=0)
output_frame.pack(fill=X, pady=20)

detected_letter_label = Label(output_frame, text="--", font=("Segoe UI", 36, "bold"), bg=STYLE_BG, fg=STYLE_ACCENT)
detected_letter_label.pack(pady=10)

sentence_label = Label(output_frame, text="Sentence: ", font=("Segoe UI", 16), bg=STYLE_BG, fg=STYLE_FG, wraplength=350, justify="left")
sentence_label.pack(pady=10, fill=X)

# Controls
control_frame = Frame(right_panel, bg=STYLE_BG)
control_frame.pack(fill=X, pady=20)

def create_btn(parent, text, cmd, color):
    # Simple wrapper for consistent buttons
    btn = Button(parent, text=text, command=cmd, font=("Segoe UI", 12, "bold"), 
                 bg=color, fg="white", activebackground="white", activeforeground=color, 
                 bd=0, padx=20, pady=10, cursor="hand2")
    return btn

# Button Grid
create_btn(control_frame, "SPACE", add_space, "#007bff").grid(row=0, column=0, padx=5, pady=5, sticky="ew")
create_btn(control_frame, "DELETE", delete_last, "#fd7e14").grid(row=0, column=1, padx=5, pady=5, sticky="ew")
create_btn(control_frame, "RESET", reset_text, "#dc3545").grid(row=1, column=0, padx=5, pady=5, sticky="ew")
create_btn(control_frame, "SPEECH", speech_to_text, "#28a745").grid(row=1, column=1, padx=5, pady=5, sticky="ew")

control_frame.columnconfigure(0, weight=1)
control_frame.columnconfigure(1, weight=1)

# Status Footer
status_label = Label(right_panel, text="Ready", font=("Segoe UI", 10), bg=STYLE_BG, fg="gray")
status_label.pack(side=BOTTOM, anchor="e")

# Initialize webcam and hand detector
print("Initializing camera...")
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Error: Could not open webcam.")
else:
    print("Webcam opened successfully.")

detector = handDetector()

# Start video loop
print("Starting video loop...")
video_loop()
root.mainloop()

# Release resources on close
cap.release()
