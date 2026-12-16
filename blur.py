"""Hide identity before the photo is turned into dots."""
import cv2
import numpy as np
from PIL import Image

MODES = ["Off", "Faces only", "Whole photo"]
# Blocks of detail left across a face, or across the whole photo (fewer = stronger)
FACE_BLOCKS = {"Light": 12, "Medium": 8, "Strong": 5}
PHOTO_BLOCKS = {"Light": 64, "Medium": 40, "Strong": 24}


def _hide(region, blocks):
    """Throw away detail by shrinking, then enlarge and smooth."""
    h, w = region.shape[:2]
    scale = blocks / max(h, w)
    small = cv2.resize(region, (max(1, round(w * scale)), max(1, round(h * scale))),
                       interpolation=cv2.INTER_AREA)
    big = cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)
    return cv2.GaussianBlur(big, (0, 0), max(1.0, max(h, w) / blocks / 3))


def find_faces(rgb):
    gray = cv2.equalizeHist(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY))
    boxes = []
    for name in ("haarcascade_frontalface_default.xml", "haarcascade_profileface.xml"):
        finder = cv2.CascadeClassifier(cv2.data.haarcascades + name)
        boxes += list(finder.detectMultiScale(gray, 1.1, 5, minSize=(30, 30)))
    return boxes


def blur_image(image, mode, strength):
    """Return (new image, number of face areas blurred)."""
    if mode == "Off":
        return image, 0
    rgb = np.array(image)
    if mode == "Whole photo":
        return Image.fromarray(_hide(rgb, PHOTO_BLOCKS[strength])), 0

    faces = find_faces(rgb)
    for x, y, w, h in faces:
        # Widen the box to cover hair, ears and chin
        x1, y1 = max(0, x - w // 5), max(0, y - h // 3)
        x2, y2 = min(rgb.shape[1], x + w + w // 5), min(rgb.shape[0], y + h + h // 5)
        rgb[y1:y2, x1:x2] = _hide(rgb[y1:y2, x1:x2], FACE_BLOCKS[strength])
    return Image.fromarray(rgb), len(faces)