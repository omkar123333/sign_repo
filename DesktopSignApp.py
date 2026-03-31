import os
import sys
import json
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import cv2
import time
import operator
from string import ascii_uppercase
from collections import deque
import tkinter as tk
from PIL import Image, ImageTk
try:
    from spellchecker import SpellChecker
except ImportError:
    SpellChecker = None

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout

def build_model_from_legacy_json(json_text):
    data = json.loads(json_text)
    layers_cfg = data.get("config", {}).get("layers", [])

    model = Sequential()
    input_shape_set = False
    for idx, layer in enumerate(layers_cfg):
        class_name = layer.get("class_name")
        cfg = layer.get("config", {})

        if class_name == "InputLayer":
            continue

        if class_name == "Conv2D":
            kwargs = dict(
                filters=cfg["filters"],
                kernel_size=tuple(cfg["kernel_size"]),
                strides=tuple(cfg.get("strides", [1, 1])),
                padding=cfg.get("padding", "valid"),
                activation=cfg.get("activation", None),
                data_format=cfg.get("data_format", "channels_last"),
                use_bias=cfg.get("use_bias", True),
                dilation_rate=tuple(cfg.get("dilation_rate", [1, 1])),
                name=cfg.get("name", f"conv2d_{idx}")
            )
            if "batch_input_shape" in cfg and cfg["batch_input_shape"]:
                shape = cfg["batch_input_shape"][1:]
                if shape and all(v is not None for v in shape):
                    kwargs["input_shape"] = tuple(shape)
                    input_shape_set = True
            model.add(Conv2D(**kwargs))
        elif class_name == "MaxPooling2D":
            model.add(MaxPooling2D(
                pool_size=tuple(cfg.get("pool_size", [2, 2])),
                strides=tuple(cfg.get("strides", [2, 2])),
                padding=cfg.get("padding", "valid"),
                data_format=cfg.get("data_format", "channels_last"),
                name=cfg.get("name", f"maxpool_{idx}")
            ))
        elif class_name == "Flatten":
            model.add(Flatten(name=cfg.get("name", f"flatten_{idx}")))
        elif class_name == "Dense":
            model.add(Dense(
                units=cfg["units"],
                activation=cfg.get("activation", None),
                use_bias=cfg.get("use_bias", True),
                name=cfg.get("name", f"dense_{idx}")
            ))
        elif class_name == "Dropout":
            model.add(Dropout(
                rate=cfg.get("rate", 0.5),
                name=cfg.get("name", f"dropout_{idx}")
            ))
    if not input_shape_set:
        model.build(input_shape=(None, 128, 128, 1))
    return model

class SignLanguageApp:
    def __init__(self):
        base_dir = os.path.dirname(os.path.abspath(__file__))
        if getattr(sys, 'frozen', False):
            base_dir = sys._MEIPASS

        try:
            self.spell = SpellChecker()
        except:
            self.spell = None

        self.vs = cv2.VideoCapture(0)
        self.vs.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.vs.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        if not self.vs.isOpened():
            print("Camera not available. Using dummy mode.")
            self.vs = None

        # Load main model
        model_dir = os.path.join(base_dir, "..", "Models")
        json_path = os.path.join(model_dir, "model_new.json")
        h5_path = os.path.join(model_dir, "model_new.h5")
        try:
            with open(json_path, "r") as f:
                model_json = f.read()
            self.model = build_model_from_legacy_json(model_json)
            self.model.load_weights(h5_path)
            print("Model loaded successfully.")
        except Exception as e:
            print(f"Model load failed: {e}. Using dummy predictions.")
            self.model = None

        self.ct = {'blank': 0}
        for c in ascii_uppercase:
            self.ct[c] = 0
        self.blank_flag = 0
        self.current_symbol = "Empty"
        self.word = ""
        self.sentence = ""

        self.root = tk.Tk()
        self.root.title("Sign Language to Text - Native Desktop App")
        self.root.geometry("1100x850")
        self.root.configure(bg='black')

        tk.Label(self.root, text="Sign Language to Text Conversion", font=("Arial", 24, "bold"), fg="white", bg="black").pack(pady=10)

        # Video panel
        self.panel = tk.Label(self.root, bg='black', width=80, height=40)
        self.panel.pack(pady=10)

        # ROI panel
        self.panel2 = tk.Label(self.root, bg='black', width=30, height=20)
        self.panel2.pack(pady=10)

        # Status labels
        frame_status = tk.Frame(self.root, bg='black')
        frame_status.pack(pady=10)

        tk.Label(frame_status, text="Character:", font=("Arial", 20, "bold"), fg="white", bg="black").pack(side=tk.LEFT)
        self.label_char = tk.Label(frame_status, text="Empty", font=("Arial", 28), fg="cyan", bg="black")
        self.label_char.pack(side=tk.LEFT, padx=10)

        tk.Label(frame_status, text="Word:", font=("Arial", 20, "bold"), fg="white", bg="black").pack(side=tk.LEFT, padx=(20,0))
        self.label_word = tk.Label(frame_status, text="", font=("Arial", 20), fg="yellow", bg="black")
        self.label_word.pack(side=tk.LEFT, padx=10)

        tk.Label(frame_status, text="Sentence:", font=("Arial", 20, "bold"), fg="white", bg="black").pack(side=tk.LEFT, padx=(20,0))
        self.label_sentence = tk.Label(frame_status, text="", font=("Arial", 16, "bold"), fg="lime", bg="black", wraplength=800)
        self.label_sentence.pack(side=tk.LEFT, padx=10)

        # Suggestions frame
        sug_frame = tk.Frame(self.root, bg='black')
        sug_frame.pack(pady=10)

        tk.Label(sug_frame, text="Suggestions:", font=("Arial", 16, "bold"), fg="red", bg="black").pack(side=tk.LEFT)
        self.btn1 = tk.Button(sug_frame, text="", font=("Arial", 14), width=12, bg="gray", fg="white", command=lambda: self.apply_suggestion(0))
        self.btn1.pack(side=tk.LEFT, padx=5)
        self.btn2 = tk.Button(sug_frame, text="", font=("Arial", 14), width=12, bg="gray", fg="white", command=lambda: self.apply_suggestion(1))
        self.btn2.pack(side=tk.LEFT, padx=5)
        self.btn3 = tk.Button(sug_frame, text="", font=("Arial", 14), width=12, bg="gray", fg="white", command=lambda: self.apply_suggestion(2))
        self.btn3.pack(side=tk.LEFT, padx=5)

        btn_frame = tk.Frame(self.root, bg='black')
        btn_frame.pack(pady=20)
        tk.Button(btn_frame, text="Clear", font=("Arial", 14), width=12, command=self.clear_all, bg="red", fg="white").pack(side=tk.LEFT, padx=10)
        tk.Button(btn_frame, text="Exit", font=("Arial", 14), width=12, command=self.on_close, bg="darkblue", fg="white").pack(side=tk.LEFT, padx=10)

        self.video_loop()

    def _safe_suggestions(self, word):
        if not self.spell or not word.strip():
            return []
        try:
            cleaned = word.strip().lower()
            candidates = self.spell.candidates(cleaned)
            return sorted(candidates, key=lambda w: self.spell.word_probability(w), reverse=True)[:3]
        except:
            return []

    def video_loop(self):
        if self.vs:
            ret, frame = self.vs.read()
            if ret:
                frame = cv2.flip(frame, 1)
                h, w = frame.shape[:2]
                x1, y1 = w//4, h//4
                x2, y2 = 3*w//4, 3*h//4
                cv2.rectangle(frame, (x1-1, y1-1), (x2+1, y2+1), (0, 255, 0), 2)
                roi = frame[y1:y2, x1:x2]
                gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
                blur = cv2.GaussianBlur(gray, (5, 5), 2)
                th3 = cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 11, 2)
                _, res = cv2.threshold(th3, 70, 255, cv2.THRESH_BINARY_INV+cv2.THRESH_OTSU)
                self.predict(res)

                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                img = Image.fromarray(frame_rgb)
                imgtk = ImageTk.PhotoImage(image=img.resize((640, 480)))
                self.panel.imgtk = imgtk
                self.panel.configure(image=imgtk)

                res_rgb = cv2.cvtColor(res, cv2.COLOR_GRAY2RGB)
                img2 = Image.fromarray(res_rgb)
                imgtk2 = ImageTk.PhotoImage(image=img2.resize((250, 250)))
                self.panel2.imgtk = imgtk2
                self.panel2.configure(image=imgtk2)
            else:
                self.label_sentence.config(text="Camera error")
        else:
            self.label_sentence.config(text="No camera")

        suggests = self._safe_suggestions(self.word)
        self.btn1.config(text=suggests[0] if suggests else "")
        self.btn2.config(text=suggests[1] if len(suggests)>1 else "")
        self.btn3.config(text=suggests[2] if len(suggests)>2 else "")

        self.label_char.config(text=self.current_symbol)
        self.label_word.config(text=self.word)
        self.label_sentence.config(text=self.sentence)

        self.root.after(30, self.video_loop)

    def predict(self, test_image):
        try:
            test_image = cv2.resize(test_image, (128, 128))
            reshaped = test_image.reshape(1, 128, 128, 1).astype(np.float32) / 255.0

            if self.model:
                result = self.model.predict(reshaped, verbose=0)[0]
            else:
                result = np.random.random(27)  # Dummy

            prediction = {'blank': float(result[0])}
            for i, c in enumerate(ascii_uppercase, 1):
                prediction[c] = float(result[i])

            pred_sorted = sorted(prediction.items(), key=operator.itemgetter(1), reverse=True)
            self.current_symbol = pred_sorted[0][0]

            # Simple acceptance logic
            self.ct[self.current_symbol] += 1
            if self.ct[self.current_symbol] > 25:
                if self.current_symbol != 'blank':
                    self.word += self.current_symbol
                else:
                    if self.word:
                        self.sentence += " " + self.word
                        self.word = ""
                # Reset
                for k in self.ct:
                    self.ct[k] = 0

        except Exception as e:
            self.current_symbol = f"Err: {str(e)[:10]}"

    def apply_suggestion(self, idx):
        suggests = self._safe_suggestions(self.word)
        if idx < len(suggests):
            self.sentence += " " + suggests[idx]
            self.word = ""

    def clear_all(self):
        self.word = ""
        self.sentence = ""

    def on_close(self):
        if self.vs:
            self.vs.release()
        self.root.destroy()

if __name__ == "__main__":
    app = SignLanguageApp()
    app.root.protocol("WM_DELETE_WINDOW", app.on_close)
    app.root.mainloop()

