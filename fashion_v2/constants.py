MODANET_CATEGORIES = [
    {"id": 1, "name": "bag"},
    {"id": 2, "name": "belt"},
    {"id": 3, "name": "boots"},
    {"id": 4, "name": "footwear"},
    {"id": 5, "name": "outer"},
    {"id": 6, "name": "dress"},
    {"id": 7, "name": "sunglasses"},
    {"id": 8, "name": "pants"},
    {"id": 9, "name": "top"},
    {"id": 10, "name": "shorts"},
    {"id": 11, "name": "skirt"},
    {"id": 12, "name": "headwear"},
    {"id": 13, "name": "scarf/tie"},
]

CATEGORY_NAMES = {0: "background", **{c["id"]: c["name"] for c in MODANET_CATEGORIES}}
NUM_CLASSES = len(MODANET_CATEGORIES) + 1
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

COLORS = [
    (230, 57, 70), (29, 53, 87), (69, 123, 157), (42, 157, 143),
    (233, 196, 106), (244, 162, 97), (155, 93, 229), (0, 187, 249),
    (239, 71, 111), (6, 214, 160), (255, 190, 11), (251, 86, 7),
    (131, 56, 236),
]
