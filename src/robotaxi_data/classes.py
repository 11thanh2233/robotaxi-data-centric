"""The 11 competition classes. Single source of truth for class ids in this repo.

The order and ids come from the organisers' competition_config.yaml (also printed in
notebooks/train_and_export.ipynb). Never renumber, reorder or add classes here.
"""

CLASSES = (
    "Car",            # 0  Ô tô con
    "Bus",            # 1  Xe buýt / xe khách
    "Truck",          # 2  Xe tải
    "Other vehicle",  # 3  Phương tiện khác
    "Motorcycle",     # 4  Xe máy (không người)
    "Motorcyclist",   # 5  Xe máy (có người): ONE mask = rider(s) + motorcycle
    "Bicycle",        # 6  Xe đạp (không người)
    "Cyclist",        # 7  Xe đạp (có người): ONE mask = rider(s) + bicycle
    "Pedestrian",     # 8  Người đi bộ
    "Sign",           # 9  Biển báo
    "Traffic light",  # 10 Đèn giao thông
)

CLASS_ID = {name: i for i, name in enumerate(CLASSES)}
NC = len(CLASSES)

# Scoring constants mirrored from the grader (competition_config.yaml). Read-only.
IMGSZ = 640
MIN_GT_AREA_PX = 64.0  # mask area at 640 scale below this is ignored by the scorer
MAX_DET = 100

# Unridden vehicle class -> ridden class.
RIDDEN = {CLASS_ID["Motorcycle"]: CLASS_ID["Motorcyclist"], CLASS_ID["Bicycle"]: CLASS_ID["Cyclist"]}
