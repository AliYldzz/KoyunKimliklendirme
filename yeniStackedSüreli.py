import os
import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import time
from pathlib import Path
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from tensorflow.keras.applications.densenet import preprocess_input as densenet_preprocess
from tensorflow.keras.applications.efficientnet import preprocess_input as effnet_preprocess

# ===============================
# 📂 Veri yolları
# ===============================
data_dir = Path.home() / "OneDrive" / "Desktop" / "Duzenli-veri-seti-aug"
val_dir = data_dir / "val"
batch_size = 32

# Class isimlerini çekelim
class_names = sorted([f.name for f in val_dir.iterdir() if f.is_dir()])

# ===============================
# 📂 Ensemble klasörleri
# ===============================
ensemble_dir = Path("ilkStacked/Ensemble"); ensemble_dir.mkdir(parents=True, exist_ok=True)
weighted_dir = Path("ilkStacked/Ağırlık"); weighted_dir.mkdir(parents=True, exist_ok=True)
stacked_dir = Path("ilkStacked/Stacked"); stacked_dir.mkdir(parents=True, exist_ok=True)

# ===============================
# 🔧 Modelleri yükleme
# ===============================
results_root = Path("sonuclar")
best_models = {
    "DenseNet201": results_root / "DenseNet201" / "DenseNet201_best.h5",
    "EfficientNetB1": results_root / "EfficientNetB1" / "EfficientNetB1_best.h5",
    "EfficientNetB2": results_root / "EfficientNetB2" / "EfficientNetB2_best.h5",
}

# Model input size ve preprocess mapping
model_info = {
    "DenseNet201": {"size": (224, 224), "preprocess": densenet_preprocess},
    "EfficientNetB1": {"size": (240, 240), "preprocess": effnet_preprocess},
    "EfficientNetB2": {"size": (260, 260), "preprocess": effnet_preprocess},
}

loaded_models = {}
for name, path in best_models.items():
    if path.exists():
        print(f"✅ {name} yüklendi.")
        loaded_models[name] = tf.keras.models.load_model(str(path))
    else:
        print(f"⚠️ {name} bulunamadı, ensemble dışında kalacak.")

# ===============================
# 🔧 Fonksiyon: Sonuçları kaydet
# ===============================
def save_results(pred, true, class_names, save_dir, model_label, elapsed=None, size_mb=None, train_time=None):
    val_present_label_indices = np.unique(true).astype(int).tolist()
    val_present_class_names = [class_names[i] for i in val_present_label_indices]

    report = classification_report(
        true,
        pred,
        labels=val_present_label_indices,
        target_names=val_present_class_names,
        output_dict=True,
        zero_division=0
    )
    cm = confusion_matrix(true, pred, labels=val_present_label_indices)

    # Confusion Matrix
    plt.figure(figsize=(max(8, len(class_names)*0.25), max(6, len(class_names)*0.25)))
    sns.heatmap(cm, annot=False, fmt="d", cmap="Blues",
                xticklabels=class_names, yticklabels=class_names)
    plt.xlabel("Tahmin"); plt.ylabel("Gerçek")
    plt.title(model_label)
    plt.tight_layout()
    plt.savefig(str(save_dir / f"{model_label}_confusion_matrix.png"), dpi=200)
    plt.close()

    # Accuracy (safe get)
    accuracy = report.get("accuracy", 0.0)
    plt.figure()
    plt.bar(["Accuracy"], [accuracy])
    plt.title(model_label)
    plt.ylim(0, 1)
    plt.savefig(str(save_dir / f"{model_label}_accuracy.png"), dpi=200)
    plt.close()

    # PPV & NPV
    cm_sum = cm.sum()
    npv_list = []
    for i in range(cm.shape[0]):
        TP = cm[i,i]
        FN = cm[i,:].sum() - TP
        FP = cm[:,i].sum() - TP
        TN = cm_sum - (TP + FP + FN)
        npv_i = TN / (TN + FN) if (TN + FN) > 0 else 0.0
        npv_list.append(npv_i)
    macro_npv = float(np.mean(npv_list)) if len(npv_list) > 0 else 0.0
    macro_precision = float(report["macro avg"]["precision"])

    # Excel kayıt
    row = {
        "Model adı": model_label,
        "Accuracy": float(accuracy),
        "F1-Score (macro)": float(report["macro avg"]["f1-score"]),
        "Recall (macro)": float(report["macro avg"]["recall"]),
        "Precision (macro)": float(report["macro avg"]["precision"]),
        "F1-Score (weighted)": float(report["weighted avg"]["f1-score"]),
        "Değerlendirilen Sınıf Sayısı (Val)": int(len(class_names)),
        "Tahmin Süresi (s)": float(elapsed) if elapsed is not None else None,
        "Eğitim Süresi (s)": float(train_time) if train_time is not None else None,
        "Model Boyutu (MB)": float(size_mb) if size_mb is not None else None,
    }
    excel_path = save_dir / "results.xlsx"
    if excel_path.exists():
        df = pd.read_excel(str(excel_path))
        df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
    else:
        df = pd.DataFrame([row])
    df.to_excel(str(excel_path), index=False)

    # PPV/NPV Excel
    ppv_npv_df = pd.DataFrame([{
        "Model adı": model_label,
        "PPV (Macro Precision)": macro_precision,
        "NPV (Macro)": macro_npv,
    }])
    ppv_npv_path = save_dir / "ppv_npv.xlsx"
    if ppv_npv_path.exists():
        df_tmp = pd.read_excel(str(ppv_npv_path))
        df_tmp = pd.concat([df_tmp, ppv_npv_df], ignore_index=True)
    else:
        df_tmp = ppv_npv_df
    df_tmp.to_excel(str(ppv_npv_path), index=False)

# ===============================
# 🧮 Soft Ensemble
# ===============================
pred_probs_list = []
val_true = None
for name, mdl in loaded_models.items():
    info = model_info[name]
    tmp_val_ds = tf.keras.utils.image_dataset_from_directory(
        str(val_dir),
        image_size=info["size"],
        batch_size=batch_size,
        class_names=class_names,
        shuffle=False
    )
    tmp_val_ds = tmp_val_ds.map(lambda x,y: (info["preprocess"](x), y))
    if val_true is None:
        val_true = np.concatenate([y.numpy() for _, y in tmp_val_ds], axis=0)

    start = time.time()
    probs = mdl.predict(tmp_val_ds, verbose=0)
    elapsed = time.time() - start

    pred_probs_list.append(probs)

soft_start = time.time()
soft_pred_probs = np.mean(pred_probs_list, axis=0)
soft_elapsed = time.time() - soft_start
soft_pred = np.argmax(soft_pred_probs, axis=1)
soft_size = sum(os.path.getsize(best_models[m].as_posix()) for m in loaded_models) / (1024*1024)
save_results(soft_pred, val_true, class_names, ensemble_dir, "SoftEnsemble(Dense201+EffB1+EffB2)", soft_elapsed, soft_size)

# ===============================
# 🧮 Weighted Ensemble
# ===============================
weights = [0.5, 0.3, 0.2]  # DenseNet201, EffB1, EffB2
weighted_start = time.time()
weighted_pred_probs = np.zeros_like(pred_probs_list[0])
for prob, w in zip(pred_probs_list, weights):
    weighted_pred_probs += prob * w
weighted_elapsed = time.time() - weighted_start
weighted_pred = np.argmax(weighted_pred_probs, axis=1)
weighted_size = soft_size  # aynı modeller kullanıldığı için
save_results(weighted_pred, val_true, class_names, weighted_dir, "WeightedEnsemble(Dense201+EffB1+EffB2)", weighted_elapsed, weighted_size)

# ===============================
# 🧮 Stacked Generalization
# ===============================
stack_X = []
for name, mdl in loaded_models.items():
    info = model_info[name]
    tmp_val_ds = tf.keras.utils.image_dataset_from_directory(
        str(val_dir),
        image_size=info["size"],
        batch_size=batch_size,
        class_names=class_names,
        shuffle=False
    )
    tmp_val_ds = tmp_val_ds.map(lambda x,y: (info["preprocess"](x), y))
    probs = mdl.predict(tmp_val_ds, verbose=0)
    stack_X.append(probs)
stack_X = np.hstack(stack_X)

# Train/Test split stacked için
unique, counts = np.unique(val_true, return_counts=True)
valid_classes = unique[counts > 1]
mask = np.isin(val_true, valid_classes)
stack_X_valid = stack_X[mask]
val_true_valid = val_true[mask]

X_train, X_test, y_train, y_test = train_test_split(
    stack_X_valid, val_true_valid, test_size=0.5, random_state=42, stratify=val_true_valid
)
meta_learner = LogisticRegression(max_iter=2000, multi_class="multinomial")

# Eğitim süresi ölçümü eklendi 🔽
train_start = time.time()
meta_learner.fit(X_train, y_train)
train_elapsed = time.time() - train_start

# Tahmin süresi ölçümü 🔽
stack_start = time.time()
stack_pred = meta_learner.predict(X_test)
stack_elapsed = time.time() - stack_start

joblib.dump(meta_learner, stacked_dir / "stacked_ensemble_model.pkl")
stacked_size = os.path.getsize(stacked_dir / "stacked_ensemble_model.pkl") / (1024 * 1024)

save_results(
    stack_pred,
    y_test,
    class_names,
    stacked_dir,
    "StackedEnsemble(Dense201+EffB1+EffB2)",
    elapsed=stack_elapsed,
    size_mb=stacked_size,
    train_time=train_elapsed
)

print("\n✅ Stacked Ensemble modeli kaydedildi!")
print("\n✅ Tüm ensemble işlemleri tamamlandı!")