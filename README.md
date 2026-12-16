# Photo to Dot Animation
Upload 1 or 2 photos. Two photos can be joined side by side, stacked, or blended.

## Run on your computer
    pip install -r requirements.txt
    streamlit run app.py

## Deploy free on Streamlit Community Cloud
1. Create a new repository on github.com.
2. Upload everything inside this folder (keep `app.py` at the top level).
   Include `.streamlit/config.toml`; hidden folders are easy to miss.
3. Go to share.streamlit.io and sign in with GitHub.
4. Click **Create app**, pick your repository and branch, set the main file to `app.py`.
5. Click **Deploy**.

If the app runs out of memory or is slow, lower Sharpness or Number of dots.
