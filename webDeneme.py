import sys
import joblib
import numpy as np
from pathlib import Path
from PIL import Image

from tensorflow.keras.applications import EfficientNetB1, EfficientNetB2, DenseNet201
from tensorflow.keras.applications.efficientnet import preprocess_input as effnet_preprocess
from tensorflow.keras.applications.densenet import preprocess_input as densenet_preprocess
from tensorflow.keras.preprocessing.image import img_to_array
from tensorflow.keras.models import Model

from PyQt5.QtWidgets import (
    QApplication, QWidget, QLabel, QPushButton, QVBoxLayout, QFileDialog,
    QProgressBar, QCheckBox
)
from PyQt5.QtGui import QPixmap, QImage
from PyQt5.QtCore import Qt, QThread, pyqtSignal

# -----------------------------
# Model yükleme
# -----------------------------
FINAL_DIR = Path("final")
meta_learner = joblib.load(FINAL_DIR / "stacked_pipeline.pkl")
class_names = joblib.load(FINAL_DIR / "class_names.pkl")

# Feature extractors
b1 = EfficientNetB1(weights="imagenet", include_top=False, pooling="avg")
b2 = EfficientNetB2(weights="imagenet", include_top=False, pooling="avg")
dn = DenseNet201(weights="imagenet", include_top=False, pooling="avg")

extractor_b1 = Model(inputs=b1.input, outputs=b1.output)
extractor_b2 = Model(inputs=b2.input, outputs=b2.output)
extractor_dn = Model(inputs=dn.input, outputs=dn.output)

def extract_features(pil_img):
    pil_img = pil_img.resize((224, 224))
    arr = img_to_array(pil_img)
    arr = np.expand_dims(arr, axis=0)

    # EfficientNet preprocess
    arr_eff = effnet_preprocess(arr.copy())
    feat_b1 = extractor_b1.predict(arr_eff, verbose=0)
    feat_b2 = extractor_b2.predict(arr_eff, verbose=0)

    # DenseNet preprocess
    arr_dn = densenet_preprocess(arr.copy())
    feat_dn = extractor_dn.predict(arr_dn, verbose=0)

    # Concatenate all
    return np.concatenate([feat_b1.flatten(), feat_b2.flatten(), feat_dn.flatten()]).reshape(1, -1)

# -----------------------------
# Worker Thread (UI donmasın)
# -----------------------------
class PredictionThread(QThread):
    finished = pyqtSignal(str, float)

    def __init__(self, pil_img):
        super().__init__()
        self.pil_img = pil_img

    def run(self):
        features = extract_features(self.pil_img)
        meta_proba = meta_learner.predict_proba(features)
        pred_idx = np.argmax(meta_proba, axis=1)[0]
        confidence = float(np.max(meta_proba))
        predicted_label = class_names[pred_idx]
        self.finished.emit(predicted_label, confidence)

# -----------------------------
# Ana Arayüz
# -----------------------------
class MainWindow(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("🐑 Sheep Face Identification (Stacked B1+B2+DenseNet201)")
        self.setGeometry(300, 100, 800, 600)

        # Resim Label (ortalı)
        self.image_label = QLabel("No image selected")
        self.image_label.setAlignment(Qt.AlignCenter)   # ortalama
        self.image_label.setStyleSheet("border: 1px dashed gray;")  # çerçeve daha şık dursun

        # Tahmin Sonucu
        self.result_label = QLabel("Guess: -")
        self.result_label.setAlignment(Qt.AlignCenter)
        self.result_label.setStyleSheet("font-size: 18px; font-weight: bold;")

        self.conf_label = QLabel("Confidence: -")
        self.conf_label.setAlignment(Qt.AlignCenter)
        self.conf_label.setStyleSheet("font-size: 16px;")

        # Progress Bar
        self.progress = QProgressBar()
        self.progress.setRange(0, 0)  # belirsiz animasyon
        self.progress.setVisible(False)

        # Buton
        self.button = QPushButton("📂 Choose İmage")
        self.button.clicked.connect(self.open_file)

        # Dark Theme Toggle
        self.dark_toggle = QCheckBox("🌙 Dark Theme")
        self.dark_toggle.stateChanged.connect(self.toggle_dark)

        # Layout
        layout = QVBoxLayout()
        layout.addWidget(self.image_label, alignment=Qt.AlignCenter)
        layout.addWidget(self.result_label)
        layout.addWidget(self.conf_label)
        layout.addWidget(self.progress)
        layout.addWidget(self.button)
        layout.addWidget(self.dark_toggle)
        self.setLayout(layout)

    def open_file(self):
        file_path, _ = QFileDialog.getOpenFileName(self, "Choose İmage", "", "Image Files (*.jpg *.jpeg *.png)")
        if file_path:
            pil_img = Image.open(file_path).convert("RGB")

            # Görseli ekrana koy (ortalı ve boyutlanmış)
            pixmap = QPixmap(file_path).scaled(400, 400, Qt.KeepAspectRatio, Qt.SmoothTransformation)
            self.image_label.setPixmap(pixmap)
            self.image_label.setFixedSize(420, 420)

            # Progress göster
            self.progress.setVisible(True)

            # Thread başlat
            self.thread = PredictionThread(pil_img)
            self.thread.finished.connect(self.show_result)
            self.thread.start()

    def show_result(self, predicted_label, confidence):
        # "koyun" ile başlayanları "sheep" ile değiştir
        display_label = predicted_label.replace("koyun", "sheep")
        self.result_label.setText(f"Guess: {display_label}")
        self.conf_label.setText(f"Confidence: {confidence:.3f}")
        self.progress.setVisible(False)

    def toggle_dark(self, state):
        if state == Qt.Checked:
            # Dark Mode
            self.setStyleSheet("""
                QWidget { background-color: #121212; color: #f5f5f5; }
                QPushButton { background-color: #2e2e2e; color: white; padding: 8px; border-radius: 8px; }
                QPushButton:hover { background-color: #444; }
                QProgressBar { border: 1px solid #444; border-radius: 5px; text-align: center; }
                QProgressBar::chunk { background-color: #00c853; }
            """)
        else:
            # Normal Mode
            self.setStyleSheet("")

# -----------------------------
# Çalıştır
# -----------------------------
if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec_())