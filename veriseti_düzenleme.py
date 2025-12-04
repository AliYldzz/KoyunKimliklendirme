import shutil
from pathlib import Path
import re

# White Suffolk kaynak klasörü
white_suffolk_src_dir = Path(r"str(Path.home())\OneDrive\Desktop\VeriSeti\White Suffolk")

# Hedef klasör
dst_dir = Path(r"str(Path.home())\OneDrive\Desktop\Düzenli-veri-seti")
dst_dir.mkdir(parents=True, exist_ok=True)

# White Suffolk regex (WA–WZ)
white_suffolk_pattern = re.compile(r"(W[A-Z])[-_ ]?(\d+)", re.IGNORECASE)

count_white_suffolk = 0

# White Suffolk işle
for img_path in white_suffolk_src_dir.rglob("*.*"):
    if img_path.suffix.lower() not in [".jpg", ".jpeg", ".png"
                                                        "", ".bmp"]:
        continue

    match = white_suffolk_pattern.search(img_path.stem)
    if match:
        sheep_code = f"{match.group(1).upper()}-{match.group(2)}"
        target_folder = dst_dir / sheep_code
        target_folder.mkdir(parents=True, exist_ok=True)

        target_file = target_folder / img_path.name
        if not target_file.exists():  # aynı dosya varsa tekrar kopyalama
            shutil.copy(img_path, target_file)
            count_white_suffolk += 1

print(f"Tamamlandı ✅ White Suffolk için {count_white_suffolk} yeni dosya kopyalandı.")