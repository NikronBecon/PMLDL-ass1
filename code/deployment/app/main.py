import os
import requests
import streamlit as st

DEFAULT_API_URL = os.environ.get("STREAMLIT_API_URL", "http://api:8000")

st.set_page_config(page_title="Cats vs Dogs", page_icon="🐾")
st.title("🐾 Cats vs Dogs — Streamlit app")

with st.sidebar:
    st.header("Settings")
    api_url = st.text_input("API URL", value=DEFAULT_API_URL)
    if st.button("Refresh metadata"):
        st.session_state.pop("metadata", None)

@st.cache_data(ttl=60)
def fetch_metadata(api_url: str):
    r = requests.get(f"{api_url}/model/metadata", timeout=10)
    r.raise_for_status()
    return r.json()

try:
    meta = st.session_state.get("metadata") or fetch_metadata(api_url)
    st.session_state["metadata"] = meta
    st.caption(f"Classes: {', '.join(meta['classes'])} • img_size={meta['img_size']}")
except Exception as e:
    st.error(f"Failed to load metadata from API: {e}")
    st.stop()

uploaded = st.file_uploader("Upload an image of a cat or dog", type=["jpg", "jpeg", "png"])

if uploaded:
    st.image(uploaded, caption="Your image", use_column_width=True)
    if st.button("Predict", type="primary"):
        try:
            files = {"file": (uploaded.name, uploaded.getvalue(), uploaded.type or "image/jpeg")}
            r = requests.post(f"{api_url}/predict", files=files, timeout=30)
            r.raise_for_status()
            data = r.json()
            st.success(f"Prediction: **{data['predicted_label']}** (#{data['predicted_index']})")
            st.write("Probabilities:")
            st.json(data["probabilities"])
        except Exception as e:
            st.error(f"Prediction failed: {e}")
else:
    st.info("Upload an image to begin.")
