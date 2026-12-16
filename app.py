import os
import tempfile

import cv2
import numpy as np
import streamlit as st
from PIL import Image, ImageOps

from blur import MODES, blur_image
from combine import LAYOUTS, combine
from dots import EFFECTS, DotAnimation

st.set_page_config(page_title="Dot Animation", page_icon="✨", layout="wide")
# Fixed footer: placed before any st.stop() so it always shows
st.markdown(
    """
    <style>
    .footer {position: fixed; left: 0; bottom: 0; width: 100%; z-index: 999999;
             padding: 8px; text-align: center; font-size: 13px;
             background: #0e1117; color: #bbb; border-top: 1px solid #333;}
    .block-container {padding-bottom: 5rem;}
    </style>
    <div class="footer">Developed by <b>@pawan yadav</b> &nbsp;|&nbsp;
    &copy; 2026 All rights reserved by <b>Vayu Yadav</b></div>
    """,
    unsafe_allow_html=True,
)

st.title("✨ Photo to Dot Animation")
st.write("Upload 1 or 2 photos and watch them rebuild from thousands of tiny dots.")

with st.sidebar:
    st.header("Settings")
    dots = st.slider("Number of dots", 10_000, 100_000, 30_000, 5_000,
                     help="More dots look more realistic, fewer look more dotted")
    effect = st.selectbox("Effect", EFFECTS, format_func=str.title)
    dot_size = st.slider("Dot size", 0.7, 1.2, 1.0, 0.05,
                         help="Smaller values leave wider gaps between dots")
    brightness = st.slider("Brightness", 1.0, 1.6, 1.1, 0.05)
    seconds = st.slider("Animation length (seconds)", 3, 10, 6)

with st.sidebar:
    st.header("Privacy")
    blur_mode = st.radio("Blur", MODES, index=1)
    strength = "Strong"
    if blur_mode != "Off":
        strength = st.select_slider("Blur strength", ["Light", "Medium", "Strong"], "Strong")

uploads = st.file_uploader("Choose up to 2 photos", type=["jpg", "jpeg", "png", "webp"],
                           accept_multiple_files=True)
if not uploads:
    st.stop()
if len(uploads) > 2:
    st.error("You can use at most 2 photos. Remove the extra ones to continue.")
    st.stop()

layout = "Single"
if len(uploads) == 2:
    layout = st.radio("How to combine", LAYOUTS, horizontal=True)
    if st.checkbox("Swap order"):
        uploads = uploads[::-1]

images = []
for upload in uploads:
    # exif_transpose keeps phone photos the right way up
    img = ImageOps.exif_transpose(Image.open(upload)).convert("RGB")
    img.thumbnail((1600, 1600))
    img, faces = blur_image(img, blur_mode, strength)
    if blur_mode == "Faces only" and not faces:
        st.warning(f"No face found in {upload.name}, so it is NOT blurred. "
                   "Choose 'Whole photo' to hide it.")
    images.append(img)

image = combine(images, layout)
st.image(image, caption="Preview: check that nobody is recognisable", width=480)

settings = (tuple(u.file_id for u in uploads), layout, dots, effect, dot_size,
            brightness, seconds,
            blur_mode, strength)

if st.button("Create animation", type="primary"):
    anim = DotAnimation(np.array(image), dots, dot_size=dot_size,
                        brightness=brightness, effect=effect)
    bar = st.progress(0.0, "Creating animation...")
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "dots.mp4")
        anim.save_video(path, seconds=seconds,
                        progress=lambda p: bar.progress(p, "Creating animation..."))
        with open(path, "rb") as f:
            video = f.read()
    png = cv2.imencode(".png", cv2.cvtColor(anim.frame(1.0), cv2.COLOR_RGB2BGR))[1].tobytes()
    bar.empty()
    st.session_state.result = (settings, video, png, anim.count)

result = st.session_state.get("result")
if result and result[0] == settings:
    _, video, png, count = result
    st.success(f"Done: {count:,} dots")
    st.caption("Open the image full screen or download it and zoom in to see each dot.")
    st.subheader("Animation")
    st.video(video, autoplay=True, muted=True)
    st.download_button("Download video", video, "dot_animation.mp4", "video/mp4")
    st.subheader("Final dot image")
    st.image(png, width="stretch")
    st.download_button("Download image", png, "dot_image.png", "image/png")
