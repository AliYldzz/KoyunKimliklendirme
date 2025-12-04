import os
from pathlib import Path

# 📂 Ana klasör yolu
root_dir = Path.home() / "OneDrive" / "Desktop" / "Düzenli-veri-seti-aug" / "train"

total_images = 0
class_counts = {}

# Alt klasörler üzerinde dön
for class_dir in root_dir.iterdir():
    if class_dir.is_dir():
        # sadece resim uzantılarını say
        image_count = len([f for f in class_dir.iterdir() if f.suffix.lower() in [".jpg", ".png", ".jpeg"]])
        class_counts[class_dir.name] = image_count
        total_images += image_count

# 📊 Sonuçları yazdır
print(f"Klasör (sınıf) sayısı: {len(class_counts)}\n")

for class_name, count in class_counts.items():
    print(f"{class_name}: {count} resim")

print(f"\nToplam resim sayısı: {total_images}")