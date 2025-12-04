import os
import time
import tensorflow as tf
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from tensorflow.keras.applications import (
    MobileNetV3Small, MobileNetV3Large
)
from tensorflow.keras.applications.convnext import preprocess_input as convnext_preprocess

# ===============================
# 📂 Veri yolları
# ===============================
data_dir = Path.home() / "OneDrive" / "Desktop" / "Duzenli-veri-seti-aug"
train_dir = data_dir / "train"
val_dir = data_dir / "val"

# Çıktı klasörleri
results_root = Path("sonuclar")
results_root.mkdir(exist_ok=True)
results_models_root = Path("sonuclarModels")
results_models_root.mkdir(exist_ok=True)

# ===============================
# ⚙️ Parametreler
# ===============================
batch_size = 32
epochs = 50
finetune_epochs = 20
model_name = "EfficientNetB1"   # 🔹 Buradan istediğin modeli seç

# ===============================
# 📋 Class isimleri
# ===============================
class_names = sorted([f.name for f in train_dir.iterdir() if f.is_dir()])
num_classes = len(class_names)

print(f"✅ Train sınıf sayısı: {len(class_names)}")
print(f"✅ Val sınıf sayısı: {len([f for f in val_dir.iterdir() if f.is_dir()])}")

# ===============================
# 🏗️ Model + preprocess ayarları
# ===============================
from tensorflow.keras.applications.resnet50 import preprocess_input as resnet_preprocess, ResNet50
from tensorflow.keras.applications.vgg16 import preprocess_input as vgg_preprocess, VGG16
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input as mobilenetv2_preprocess, MobileNetV2
from tensorflow.keras.applications.mobilenet_v3 import preprocess_input as mobilenetv3_preprocess
from tensorflow.keras.applications.densenet import preprocess_input as densenet_preprocess, DenseNet121, DenseNet169, DenseNet201
from tensorflow.keras.applications.inception_v3 import preprocess_input as inception_preprocess, InceptionV3
from tensorflow.keras.applications.xception import preprocess_input as xception_preprocess, Xception
from tensorflow.keras.applications.nasnet import preprocess_input as nasnet_preprocess, NASNetMobile, NASNetLarge
from tensorflow.keras.applications.efficientnet import (
    preprocess_input as effnet_preprocess,
    EfficientNetB0, EfficientNetB1, EfficientNetB2, EfficientNetB3, EfficientNetB5
)

model_params = {
    "ResNet50":       {"model": ResNet50,        "img_size": (224, 224), "preprocess": resnet_preprocess},
    "VGG16":          {"model": VGG16,           "img_size": (224, 224), "preprocess": vgg_preprocess},
    "MobileNetV2":    {"model": MobileNetV2,     "img_size": (224, 224), "preprocess": mobilenetv2_preprocess},
    "MobileNetV3Small":{"model": MobileNetV3Small,"img_size": (224, 224), "preprocess": mobilenetv3_preprocess},
    "MobileNetV3Large":{"model": MobileNetV3Large,"img_size": (224, 224), "preprocess": mobilenetv3_preprocess},
    "EfficientNetB0": {"model": EfficientNetB0,  "img_size": (224, 224), "preprocess": effnet_preprocess},
    "EfficientNetB1": {"model": EfficientNetB1,  "img_size": (240, 240), "preprocess": effnet_preprocess},
    "EfficientNetB2": {"model": EfficientNetB2,  "img_size": (260, 260), "preprocess": effnet_preprocess},
    "EfficientNetB3": {"model": EfficientNetB3,  "img_size": (300, 300), "preprocess": effnet_preprocess},
    "EfficientNetB5": {"model": EfficientNetB5,  "img_size": (300, 300), "preprocess": effnet_preprocess},
    "InceptionV3":    {"model": InceptionV3,     "img_size": (299, 299), "preprocess": inception_preprocess},
    "DenseNet121":    {"model": DenseNet121,     "img_size": (224, 224), "preprocess": densenet_preprocess},
    "DenseNet169":    {"model": DenseNet169,     "img_size": (224, 224), "preprocess": densenet_preprocess},
    "DenseNet201":    {"model": DenseNet201,     "img_size": (224, 224), "preprocess": densenet_preprocess},
    "Xception":       {"model": Xception,        "img_size": (299, 299), "preprocess": xception_preprocess},
    "NASNetMobile":   {"model": NASNetMobile,    "img_size": (224, 224), "preprocess": nasnet_preprocess},
    "NASNetLarge":    {"model": NASNetLarge,     "img_size": (331, 331), "preprocess": nasnet_preprocess},
}

assert model_name in model_params, f"Geçersiz model_name: {model_name}"
params = model_params[model_name]
BaseModel = params["model"]
img_size = params["img_size"]
preprocess_func = params["preprocess"]

# ===============================
# 📂 Dataset yükleme
# ===============================
raw_train_ds = tf.keras.utils.image_dataset_from_directory(
    str(train_dir), image_size=img_size, batch_size=batch_size, class_names=class_names
)
raw_val_ds = tf.keras.utils.image_dataset_from_directory(
    str(val_dir), image_size=img_size, batch_size=batch_size, class_names=class_names
)

# Her modelin kendi preprocess_input'u
train_ds = raw_train_ds.map(lambda x, y: (preprocess_func(x), y))
val_ds = raw_val_ds.map(lambda x, y: (preprocess_func(x), y))

AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.cache().shuffle(1000).prefetch(buffer_size=AUTOTUNE)
val_ds = val_ds.cache().prefetch(buffer_size=AUTOTUNE)

# ===============================
# 🏗️ Model tanımlama
# ===============================
base_model = BaseModel(input_shape=img_size + (3,), include_top=False, weights="imagenet")
base_model.trainable = False

model = tf.keras.Sequential([
    base_model,
    tf.keras.layers.GlobalAveragePooling2D(),
    tf.keras.layers.Dropout(0.3),
    tf.keras.layers.Dense(num_classes, activation="softmax")
])

model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
              loss="sparse_categorical_crossentropy",
              metrics=["accuracy"])

# Çıktı klasörü
model_dir = results_root / model_name
model_dir.mkdir(parents=True, exist_ok=True)

# ===============================
# ⏹️ Callbackler
# ===============================
checkpoint_path = model_dir / f"{model_name}_best.h5"

early_stop = EarlyStopping(
    monitor="val_loss",
    patience=3,
    min_delta=0.001,
    restore_best_weights=True,
    verbose=1
)

checkpoint = ModelCheckpoint(
    filepath=str(checkpoint_path),
    monitor="val_loss",
    save_best_only=True,       # sadece en iyi modeli kaydet
    save_weights_only=False,   # tüm modeli .h5 olarak kaydet
    verbose=1
)

# ===============================
# 🏋️ Eğitim (Fine-tuning öncesi)
# ===============================
start_time = time.time()
history = model.fit(train_ds, validation_data=val_ds, epochs=epochs, callbacks=[early_stop, checkpoint])
train_time_ms = (time.time() - start_time) * 1000

# ===============================
# 🔎 Validation (öncesi)
# ===============================
val_true = np.concatenate([y.numpy() for x, y in val_ds], axis=0)
val_present_label_indices = np.unique(val_true).astype(int).tolist()
val_present_class_names = [class_names[i] for i in val_present_label_indices]

val_pred_probs = model.predict(val_ds)
val_pred = np.argmax(val_pred_probs, axis=1)

report = classification_report(
    val_true, val_pred,
    labels=val_present_label_indices,
    target_names=val_present_class_names,
    output_dict=True, zero_division=0
)
cm = confusion_matrix(val_true, val_pred, labels=val_present_label_indices)
val_loss, val_accuracy = model.evaluate(val_ds, verbose=0)

# ===============================
# 📈 Grafikleri kaydet (öncesi)
# ===============================
plt.figure(figsize=(max(8, len(val_present_class_names)*0.25), max(6, len(val_present_class_names)*0.25)))
sns.heatmap(cm, annot=False, fmt="d", cmap="Blues",
            xticklabels=val_present_class_names, yticklabels=val_present_class_names)
plt.xlabel("Tahmin")
plt.ylabel("Gerçek")
plt.title(f"{model_name} - Confusion Matrix (Pre)")
plt.tight_layout()
plt.savefig(str(model_dir / f"{model_name}_confusion_matrix_pre.png"), dpi=200)
plt.close()

# Loss
plt.figure()
plt.plot(history.history.get("loss", []), label="Train Loss")
plt.plot(history.history.get("val_loss", []), label="Val Loss")
plt.legend(); plt.title(f"{model_name} - Loss (Pre)")
plt.tight_layout(); plt.savefig(str(model_dir / f"{model_name}_loss_pre.png"), dpi=200); plt.close()

# Accuracy
plt.figure()
plt.plot(history.history.get("accuracy", []), label="Train Acc")
plt.plot(history.history.get("val_accuracy", []), label="Val Acc")
plt.legend(); plt.title(f"{model_name} - Accuracy (Pre)")
plt.tight_layout(); plt.savefig(str(model_dir / f"{model_name}_accuracy_pre.png"), dpi=200); plt.close()

# ===============================
# 📊 PPV (macro precision) & NPV (macro) - öncesi
# ===============================
macro_precision = report["macro avg"]["precision"]
cm_sum = cm.sum()
npv_list = []
for i in range(cm.shape[0]):
    TP = cm[i, i]
    FN = cm[i, :].sum() - TP
    FP = cm[:, i].sum() - TP
    TN = cm_sum - (TP + FP + FN)
    npv_i = TN / (TN + FN) if (TN + FN) > 0 else 0.0
    npv_list.append(npv_i)
macro_npv = float(np.mean(npv_list)) if len(npv_list) > 0 else 0.0

# ===============================
# 📊 Excel kayıt (öncesi)
# ===============================
model_size_mb_pre = os.path.getsize(str(checkpoint_path)) / (1024 * 1024) if checkpoint_path.exists() else np.nan

row_pre = {
    "Model adı": model_name,
    "Accuracy": float(val_accuracy),
    "F1-Score (macro)": float(report["macro avg"]["f1-score"]),
    "Recall (macro)": float(report["macro avg"]["recall"]),
    "Precision (macro)": float(report["macro avg"]["precision"]),
    "F1-Score (weighted)": float(report["weighted avg"]["f1-score"]),
    "Boyut (MB)": float(model_size_mb_pre),
    "Hız (ms)": float(train_time_ms),
    "Değerlendirilen Sınıf Sayısı (Val)": int(len(val_present_class_names))
}
excel_pre = results_models_root / "hamModelSonuclar.xlsx"
if excel_pre.exists():
    df = pd.read_excel(str(excel_pre))
    df = pd.concat([df, pd.DataFrame([row_pre])], ignore_index=True)
else:
    df = pd.DataFrame([row_pre])
df.to_excel(str(excel_pre), index=False)

ppv_npv_df = pd.DataFrame([{
    "Model adı": model_name,
    "PPV (Macro Precision)": float(macro_precision),
    "NPV (Macro)": float(macro_npv),
    "Durum": "Fine-tuning Öncesi"
}])
ppv_npv_path = results_models_root / "ppv_npv.xlsx"
if ppv_npv_path.exists():
    df_tmp = pd.read_excel(str(ppv_npv_path))
    df_tmp = pd.concat([df_tmp, ppv_npv_df], ignore_index=True)
else:
    df_tmp = ppv_npv_df
df_tmp.to_excel(str(ppv_npv_path), index=False)

# ===============================
# 🔧 Fine-tuning
# ===============================
base_model.trainable = True
# Son 50 katmanı serbest bırak, geri kalanı dondur
if len(base_model.layers) > 50:
    for layer in base_model.layers[:-50]:
        layer.trainable = False

model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
              loss="sparse_categorical_crossentropy",
              metrics=["accuracy"])

start_time = time.time()
history_ft = model.fit(train_ds, validation_data=val_ds, epochs=finetune_epochs,
                       callbacks=[early_stop, checkpoint])
finetune_time_ms = (time.time() - start_time) * 1000

# ===============================
# 🔎 Validation (sonrası)
# ===============================
val_pred_probs_ft = model.predict(val_ds)
val_pred_ft = np.argmax(val_pred_probs_ft, axis=1)

report_ft = classification_report(
    val_true, val_pred_ft,
    labels=val_present_label_indices,
    target_names=val_present_class_names,
    output_dict=True, zero_division=0
)
cm_ft = confusion_matrix(val_true, val_pred_ft, labels=val_present_label_indices)
val_loss_ft, val_accuracy_ft = model.evaluate(val_ds, verbose=0)

# ===============================
# 📈 Grafikleri kaydet (sonrası)
# ===============================
plt.figure(figsize=(max(8, len(val_present_class_names)*0.25), max(6, len(val_present_class_names)*0.25)))
sns.heatmap(cm_ft, annot=False, fmt="d", cmap="Blues",
            xticklabels=val_present_class_names, yticklabels=val_present_class_names)
plt.xlabel("Tahmin")
plt.ylabel("Gerçek")
plt.title(f"{model_name} - Confusion Matrix (Fine-tuning Sonrası)")
plt.tight_layout()
plt.savefig(str(model_dir / f"{model_name}_confusion_matrix_ft.png"), dpi=200)
plt.close()

# Loss (sonrası)
plt.figure()
plt.plot(history_ft.history.get("loss", []), label="Train Loss (FT)")
plt.plot(history_ft.history.get("val_loss", []), label="Val Loss (FT)")
plt.legend(); plt.title(f"{model_name} - Loss (Fine-tuning)")
plt.tight_layout(); plt.savefig(str(model_dir / f"{model_name}_loss_ft.png"), dpi=200); plt.close()

# Accuracy (sonrası)
plt.figure()
plt.plot(history_ft.history.get("accuracy", []), label="Train Acc (FT)")
plt.plot(history_ft.history.get("val_accuracy", []), label="Val Acc (FT)")
plt.legend(); plt.title(f"{model_name} - Accuracy (Fine-tuning)")
plt.tight_layout(); plt.savefig(str(model_dir / f"{model_name}_accuracy_ft.png"), dpi=200); plt.close()

# ===============================
# 📊 PPV/NPV (sonrası)
# ===============================
cm_sum_ft = cm_ft.sum()
npv_list_ft = []
for i in range(cm_ft.shape[0]):
    TP = cm_ft[i, i]
    FN = cm_ft[i, :].sum() - TP
    FP = cm_ft[:, i].sum() - TP
    TN = cm_sum_ft - (TP + FP + FN)
    npv_i = TN / (TN + FN) if (TN + FN) > 0 else 0.0
    npv_list_ft.append(npv_i)
macro_npv_ft = float(np.mean(npv_list_ft)) if len(npv_list_ft) > 0 else 0.0
macro_precision_ft = float(report_ft["macro avg"]["precision"])

ppv_npv_df_ft = pd.DataFrame([{
    "Model adı": model_name,
    "PPV (Macro Precision)": macro_precision_ft,
    "NPV (Macro)": macro_npv_ft,
    "Durum": "Fine-tuning Sonrası"
}])
if ppv_npv_path.exists():
    df_tmp = pd.read_excel(str(ppv_npv_path))
    df_tmp = pd.concat([df_tmp, ppv_npv_df_ft], ignore_index=True)
else:
    df_tmp = ppv_npv_df_ft
df_tmp.to_excel(str(ppv_npv_path), index=False)

# ===============================
# 📊 Excel kayıt (sonrası)
# ===============================
model_size_mb_ft = os.path.getsize(str(checkpoint_path)) / (1024 * 1024) if checkpoint_path.exists() else np.nan

row_ft = {
    "Model adı": model_name,
    "Accuracy": float(val_accuracy_ft),
    "F1-Score (macro)": float(report_ft["macro avg"]["f1-score"]),
    "Recall (macro)": float(report_ft["macro avg"]["recall"]),
    "Precision (macro)": float(report_ft["macro avg"]["precision"]),
    "F1-Score (weighted)": float(report_ft["weighted avg"]["f1-score"]),
    "Boyut (MB)": float(model_size_mb_ft),
    "Hız (ms)": float(finetune_time_ms),
    "Değerlendirilen Sınıf Sayısı (Val)": int(len(val_present_class_names))
}
excel_ft = results_models_root / "fineTuningSonuc.xlsx"
if excel_ft.exists():
    df = pd.read_excel(str(excel_ft))
    df = pd.concat([df, pd.DataFrame([row_ft])], ignore_index=True)
else:
    df = pd.DataFrame([row_ft])
df.to_excel(str(excel_ft), index=False)

# ===============================
# 📊 Karşılaştırmalı Tek Grafikler
# ===============================
# Loss Comparison
plt.figure()
plt.plot(history.history.get("loss", []), label="Train Loss (Pre)")
plt.plot(history.history.get("val_loss", []), label="Val Loss (Pre)")
plt.plot(history_ft.history.get("loss", []), label="Train Loss (FT)")
plt.plot(history_ft.history.get("val_loss", []), label="Val Loss (FT)")
plt.axvline(x=epochs, color="red", linestyle="--", label="Fine-tuning Start")

plt.legend()
plt.title(f"{model_name} - Loss Comparison")
plt.tight_layout()
plt.savefig(str(model_dir / f"{model_name}_loss_comparison.png"), dpi=200)
plt.close()

# Accuracy Comparison
plt.figure()
plt.plot(history.history.get("accuracy", []), label="Train Acc (Pre)")
plt.plot(history.history.get("val_accuracy", []), label="Val Acc (Pre)")
plt.plot(history_ft.history.get("accuracy", []), label="Train Acc (FT)")
plt.plot(history_ft.history.get("val_accuracy", []), label="Val Acc (FT)")
plt.axvline(x=epochs, color="red", linestyle="--", label="Fine-tuning Start")

plt.legend()
plt.title(f"{model_name} - Accuracy Comparison")
plt.tight_layout()
plt.savefig(str(model_dir / f"{model_name}_accuracy_comparison.png"), dpi=200)
plt.close()

print("\n✅ Tüm sonuçlar kaydedildi!")
print(f" - Model klasörü: {str(model_dir)}")
print(f" - Ortak Excel klasörü: {str(results_models_root)}")