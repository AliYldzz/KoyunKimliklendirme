import os
from pathlib import Path
import shutil

# 📂 Validation klasörünün yolu
val_dir = Path.home() / "OneDrive" / "Desktop" / "Deneme-veri-seti-aug" / "val"

empty_folders = []
class_counts = {}

# Her klasörü dolaş
for folder in val_dir.iterdir():
    if folder.is_dir():
        files = list(folder.glob("*.*"))  # resimleri say
        count = len(files)
        class_counts[folder.name] = count
        if count == 0:
            empty_folders.append(folder)

# 📊 Sonuçları yazdır
print("📊 Validation klasöründeki resim sayıları:\n")
total_images = 0
for cls, count in sorted(class_counts.items()):
    print(f"- {cls}: {count}")
    total_images += count

print(f"\n📌 Toplam resim sayısı: {total_images}")
print(f"📌 Toplam klasör sayısı: {len(class_counts)}")
print(f"📌 Boş klasör sayısı: {len(empty_folders)}")

# ❌ Boş klasörleri sil
if empty_folders:
    print("\n❌ Boş klasörler siliniyor...")
    for f in empty_folders:
        shutil.rmtree(f)  # klasörü sil
        print(f"- Silindi: {f.name}")
    print("\n✅ Tüm boş klasörler silindi.")
else:
    print("\n✅ Hiç boş klasör yok.")