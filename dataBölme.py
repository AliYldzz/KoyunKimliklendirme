import os
import shutil
import random
import openpyxl
from pathlib import Path

# 📂 Kaynak klasör (augment edilmiş dataset)
src_dir = Path.home() / "OneDrive" / "Desktop" / "Düzenli-veri-seti-isimlendirme"
dst_dir = Path.home() / "OneDrive" / "Desktop" / "Deneme-veri-seti-split"
dst_dir.mkdir(parents=True, exist_ok=True)

train_ratio = 0.8
report_rows = []

# Sayım listeleri
one_image_classes = []
two_image_classes = []
more_image_classes = []

# 📦 Her sınıf için ayrı işlem
for class_dir in src_dir.iterdir():
    if not class_dir.is_dir():
        continue

    images = list(class_dir.glob("*.*"))
    random.shuffle(images)
    n_total = len(images)

    # 🔹 Kategoriye göre ayır
    if n_total == 1:
        one_image_classes.append((class_dir.name, [img.name for img in images]))
        splits = {"train": images, "val": []}
        note = "VAL’de temsil yok (1 resim)"
    elif n_total == 2:
        two_image_classes.append((class_dir.name, [img.name for img in images]))
        splits = {"train": images, "val": []}
        note = "VAL’de temsil yok (2 resim)"
    else:
        more_image_classes.append((class_dir.name, n_total))
        n_train = max(1, int(n_total * train_ratio))
        n_val = n_total - n_train
        splits = {
            "train": images[:n_train],
            "val": images[n_train:]
        }
        note = "OK"

        # Emin olalım ki val boş kalmasın
        if len(splits["val"]) == 0 and len(splits["train"]) > 1:
            splits["val"].append(splits["train"].pop())

    # 🔹 Kopyalama işlemi (boş klasörler de oluşacak)
    for split_name, split_files in splits.items():
        save_folder = dst_dir / split_name / class_dir.name
        save_folder.mkdir(parents=True, exist_ok=True)
        for img_path in split_files:
            shutil.copy(img_path, save_folder / img_path.name)

    # 🔹 Rapor için ekle
    report_rows.append([
        class_dir.name,      # Class
        n_total,             # Total
        len(splits["train"]),# Train
        len(splits["val"]),  # Val
        note                 # Note
    ])

# 📊 Excel dosyası oluşturma
report_path = dst_dir / "split_report.xlsx"
wb = openpyxl.Workbook()
ws = wb.active
ws.title = "Split Report"

# Başlık satırı
headers = ["Class", "Total", "Train", "Val", "Note"]
ws.append(headers)

# Verileri ekle
for row in report_rows:
    ws.append(row)

# Kaydet
wb.save(report_path)

# 📊 Terminal çıktısı
print("\n==== ÖZET RAPOR ====")

print(f"\n📌 1 resimli sınıflar: {len(one_image_classes)}")
for cname, files in one_image_classes:
    print(f"  - {cname}: {files}")

print(f"\n📌 2 resimli sınıflar: {len(two_image_classes)}")
for cname, files in two_image_classes:
    print(f"  - {cname}: {files}")

print(f"\n📌 ≥3 resimli sınıflar: {len(more_image_classes)}")
for cname, count in more_image_classes:
    print(f"  - {cname}: {count} resim")

print("\n✅ Veri seti özel kurallarla bölündü.")
print(f"Kaydedildi: {dst_dir}")
print(f"Excel Rapor: {report_path}")