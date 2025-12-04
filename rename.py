import os
import shutil
from pathlib import Path

# Kaynak klasör (eski dataset)
src_dir = Path.home() / "OneDrive" / "Desktop" / "Düzenli-veri-seti"

# Hedef klasör (yeni isimlendirilmiş dataset)
dst_dir = Path.home() / "OneDrive" / "Desktop" / "Düzenli-veri-seti-isimlendirme"
os.makedirs(dst_dir, exist_ok=True)

# Kaynak klasördeki klasörleri sırala
folders = [f for f in os.listdir(src_dir) if os.path.isdir(os.path.join(src_dir, f))]

# Sıralı şekilde kopyala ve yeniden adlandır
for i, folder in enumerate(sorted(folders), start=1):
    old_path = os.path.join(src_dir, folder)
    new_name = f"koyun{i}"
    new_path = os.path.join(dst_dir, new_name)

    # Klasörü kopyala
    shutil.copytree(old_path, new_path)
    print(f"{folder} → {new_name}")

print("✅ Yeni klasör oluşturuldu ve tüm alt klasörler yeniden adlandırıldı.")