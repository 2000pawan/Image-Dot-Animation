"""Join two photos into one before turning it into dots."""
from PIL import Image, ImageOps

LAYOUTS = ["Side by side", "Top and bottom", "Blend"]


def combine(images, layout):
    if len(images) == 1:
        return images[0]
    a, b = images

    if layout == "Blend":
        # Crop the second photo to the first one's shape, then mix them equally
        return Image.blend(a, ImageOps.fit(b, a.size), 0.5)

    if layout == "Side by side":
        height = min(a.height, b.height)
        a, b = (im.resize((max(1, round(im.width * height / im.height)), height))
                for im in (a, b))
        canvas = Image.new("RGB", (a.width + b.width, height))
        canvas.paste(a, (0, 0))
        canvas.paste(b, (a.width, 0))
        return canvas

    width = min(a.width, b.width)
    a, b = (im.resize((width, max(1, round(im.height * width / im.width))))
            for im in (a, b))
    canvas = Image.new("RGB", (width, a.height + b.height))
    canvas.paste(a, (0, 0))
    canvas.paste(b, (0, a.height))
    return canvas
