import os
from pathlib import Path
import cv2
import albumentations as A
import numpy as np

# 📂 Kaynak klasör
src_dir = Path.home() / "OneDrive" / "Desktop" / "Deneme-veri-seti-split" / "train"
dst_dir = Path.home() / "OneDrive" / "Desktop" / "Deneme-veri-seti-aug" / "train"
dst_dir.mkdir(parents=True, exist_ok=True)

# 🎯 5 tek augmentasyon
single_augs = [
    ("vertflip", A.VerticalFlip(p=1)),
    ("brightcont", A.RandomBrightnessContrast(brightness_limit=0.25, contrast_limit=0.25, p=1)),
    ("noise", A.GaussNoise(var_limit=(10, 40), p=1)),
    ("blur", A.MotionBlur(blur_limit=5, p=1)),
    ("hsv", A.HueSaturationValue(hue_shift_limit=10, sat_shift_limit=15, val_shift_limit=10, p=1))
]

# 🎯 5 kombine augmentasyon
combo_augs = [
    ("vertflip_noise", A.Compose([A.VerticalFlip(p=1), A.GaussNoise(var_limit=(10, 40), p=1)])),
    ("horflip_bright", A.Compose([A.HorizontalFlip(p=1), A.RandomBrightnessContrast(brightness_limit=0.25, contrast_limit=0.25, p=1)])),
    ("rotate_blur", A.Compose([A.Rotate(limit=20, p=1), A.MotionBlur(blur_limit=5, p=1)])),
    ("persp_distort", A.Compose([A.Perspective(scale=(0.02, 0.05), p=1), A.OpticalDistortion(distort_limit=0.03, shift_limit=0.03, p=1)])),
    ("shadow_hsv", A.Compose([A.RandomShadow(p=1), A.HueSaturationValue(hue_shift_limit=10, sat_shift_limit=15, val_shift_limit=10, p=1)]))
]

total_original = 0
total_augmented = 0

for img_path in src_dir.rglob("*.*"):
    if img_path.suffix.lower() not in [".jpg", ".jpeg", ".png", ".bmp"]:
        continue

    try:
        img_array = np.fromfile(str(img_path), dtype=np.uint8)
        image = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
    except:
        print(f"❌ Okunamadı: {img_path}")
        continue

    if image is None:
        print(f"❌ Bozuk dosya: {img_path}")
        continue

    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # Kaydetme klasörünü ayarla
    relative_path = img_path.relative_to(src_dir)
    save_folder = dst_dir / relative_path.parent
    save_folder.mkdir(parents=True, exist_ok=True)

    # Orijinali kaydet
    resized_original = cv2.resize(image, (224, 224))
    _, buffer = cv2.imencode(img_path.suffix, cv2.cvtColor(resized_original, cv2.COLOR_RGB2BGR))
    buffer.tofile(str(save_folder / img_path.name))
    total_original += 1

    # 5 tek augmentasyon
    for name, aug in single_augs:
        augmented = aug(image=image)["image"]
        augmented = cv2.resize(augmented, (224, 224))
        save_name = f"{img_path.stem}_single_{name}{img_path.suffix}"
        _, buffer = cv2.imencode(img_path.suffix, cv2.cvtColor(augmented, cv2.COLOR_RGB2BGR))
        buffer.tofile(str(save_folder / save_name))
        total_augmented += 1

    # 5 kombine augmentasyon
    for name, aug in combo_augs:
        augmented = aug(image=image)["image"]
        augmented = cv2.resize(augmented, (224, 224))
        save_name = f"{img_path.stem}_combo_{name}{img_path.suffix}"
        _, buffer = cv2.imencode(img_path.suffix, cv2.cvtColor(augmented, cv2.COLOR_RGB2BGR))
        buffer.tofile(str(save_folder / save_name))
        total_augmented += 1

    print(f"📷 {img_path.name}: 5 tek + 5 kombine augmentasyon üretildi")

print("\n✅ Tamamlandı.")
print(f"Orijinal görüntü sayısı: {total_original}")
print(f"Augmentasyon sayısı: {total_augmented}")
print(f"Toplam: {total_original + total_augmented}")