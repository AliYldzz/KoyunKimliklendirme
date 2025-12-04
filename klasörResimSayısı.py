import os
import pandas as pd
from pathlib import Path
# 🔹 Buraya kendi klasör yolunu yaz
dataset_path = Path.home() / "OneDrive" / "Desktop" / "Düzenli-veri-seti-isimlendirme"

# 🔹 Görselleri saymak için liste oluştur
data = []

# 🔹 Her klasörü (kimlik klasörü) dolaş
for folder_name in os.listdir(dataset_path):
    folder_path = os.path.join(dataset_path, folder_name)

    # sadece klasör olanları al
    if os.path.isdir(folder_path):
        # klasör içindeki dosya sayısını bul (görsel uzantılarına göre filtrele)
        image_count = len([
            f for f in os.listdir(folder_path)
            if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff'))
        ])

        data.append({
            "Kimlik": folder_name,
            "Görsel_Sayısı": image_count
        })

# 🔹 Sonuçları DataFrame'e dönüştür
df = pd.DataFrame(data)

# 🔹 Görsel sayısına göre sıralayalım (isteğe bağlı)
df = df.sort_values(by="Görsel_Sayısı", ascending=False).reset_index(drop=True)

# 🔹 Ekrana yazdır
print(df)

# 🔹 CSV olarak kaydetmek istersen
df.to_csv("kimlik_gorsel_sayilari.csv", index=False, encoding="utf-8-sig")

# 🔹 Özet bilgi
print(f"\nToplam kimlik sayısı: {len(df)}")
print(f"Minimum görsel sayısı: {df['Görsel_Sayısı'].min()}")
print(f"Maksimum görsel sayısı: {df['Görsel_Sayısı'].max()}")
print(f"Ortalama görsel sayısı: {df['Görsel_Sayısı'].mean():.2f}")
print(f"Standart sapma: {df['Görsel_Sayısı'].std():.2f}")