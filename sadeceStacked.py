import os
import time
import joblib
import numpy as np
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from tensorflow.keras.applications import EfficientNetB1, EfficientNetB2, DenseNet201
from tensorflow.keras.applications.efficientnet import preprocess_input as effnet_preprocess
from tensorflow.keras.applications.densenet import preprocess_input as densenet_preprocess
from tensorflow.keras.preprocessing.image import img_to_array, load_img
from tensorflow.keras.models import Model

# ----------------------------
# 1. Modelleri yükle
# ----------------------------
print("[INFO] Modeller yükleniyor...")
t0 = time.time()

b1 = EfficientNetB1(weights="imagenet", include_top=False, pooling="avg")
b2 = EfficientNetB2(weights="imagenet", include_top=False, pooling="avg")
dn = DenseNet201(weights="imagenet", include_top=False, pooling="avg")

extractor_b1 = Model(inputs=b1.input, outputs=b1.output)
extractor_b2 = Model(inputs=b2.input, outputs=b2.output)
extractor_dn = Model(inputs=dn.input, outputs=dn.output)

print(f"[OK] Modeller yüklendi. Süre: {time.time() - t0:.2f} sn")

# ----------------------------
# 2. Feature extractor
# ----------------------------
def extract_features(img_path):
    img = load_img(img_path, target_size=(224, 224))
    arr = img_to_array(img)
    arr = np.expand_dims(arr, axis=0)

    # EfficientNet preprocess
    arr_eff = effnet_preprocess(arr.copy())
    feat_b1 = extractor_b1.predict(arr_eff, verbose=0)
    feat_b2 = extractor_b2.predict(arr_eff, verbose=0)

    # DenseNet preprocess
    arr_dn = densenet_preprocess(arr.copy())
    feat_dn = extractor_dn.predict(arr_dn, verbose=0)

    # Concatenate
    return np.concatenate([feat_b1.flatten(), feat_b2.flatten(), feat_dn.flatten()])

# ----------------------------
# 3. Dataset
# ----------------------------
DATA_DIR = Path.home() / "OneDrive" / "Desktop" / "Duzenli-veri-seti-aug" / "train"

X, y = [], []
class_names = sorted([d.name for d in DATA_DIR.iterdir() if d.is_dir()])

print("[INFO] Dataset işleniyor...")
for label_idx, class_name in enumerate(class_names):
    img_files = list((DATA_DIR / class_name).glob("*.jpg"))
    print(f" - {class_name}: {len(img_files)} resim")
    for img_path in img_files:
        feat = extract_features(str(img_path))
        X.append(feat)
        y.append(label_idx)

X = np.array(X)
y = np.array(y)
print(f"[OK] Dataset tamamlandı. Toplam {len(X)} örnek")

# ----------------------------
# 4. Meta-learner
# ----------------------------
print("[INFO] LogisticRegression eğitiliyor...")
meta_learner = LogisticRegression(max_iter=2000, verbose=1)
meta_learner.fit(X, y)
print("[OK] Eğitim tamamlandı.")

# ----------------------------
# 5. Kaydet
# ----------------------------
FINAL_DIR = Path("final")
FINAL_DIR.mkdir(exist_ok=True)

joblib.dump(meta_learner, FINAL_DIR / "stacked_pipeline.pkl")
joblib.dump(class_names, FINAL_DIR / "class_names.pkl")

print(f"[OK] Final klasörü kaydedildi ✅ ({FINAL_DIR.resolve()})")