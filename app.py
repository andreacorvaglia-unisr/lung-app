"""The web app: upload a CT slice, see the lungs found by your model.

Run it with:   uv run streamlit run app.py

How Streamlit works: this is a normal Python file. Streamlit runs it from the first line to the last and
draws on the page what the st. commands ask for. Every time the user does something (uploads a file),
Streamlit runs the whole file again, from the top.

The model, the preprocessing and the prediction are in model.py: this file only shows them on a page.
"""
import tempfile

import numpy as np
import streamlit as st

from model import MODEL_PATH, lung_area_cm2, load_model, segment

# ----------------------------------------------------------
# Text: title, one line of description, a note
# ----------------------------------------------------------
# Make the app yours: change the title and put your name in the caption.
st.title("Lung segmentation (Andrea Corvaglia)")
st.write("Upload a chest CT slice (NIfTI file) and the model finds the lungs.")
st.caption("Student project, Health Informatics hands-on session.")


# ----------------------------------------------------------
# The model, loaded once
# ----------------------------------------------------------
# Streamlit runs the file again at every click. @st.cache_resource keeps the result of the function
# in memory, so the model is loaded only the first time.
@st.cache_resource
def get_model():
    return load_model()


if not MODEL_PATH.exists():
    st.error("lung_segmenter.pth not found. Copy your model next to app.py "
             "(or, if you do not have it, the one in the folder 'pretrained').")
    st.stop()                      # st.stop() ends the run here: nothing below is shown

model = get_model()


# ----------------------------------------------------------
# Upload a file
# ----------------------------------------------------------
uploaded_file = st.file_uploader("CT slice (.nii or .nii.gz)", type=["nii", "gz"])

if uploaded_file is None:          # nothing uploaded yet
    st.info("Upload a file to start. You can use the files in the folder 'samples'.")
    st.stop()

# segment() wants the path of a file: save the uploaded bytes to a temporary file
suffix = ".nii.gz" if uploaded_file.name.endswith(".gz") else ".nii"
with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
    tmp.write(uploaded_file.getvalue())
image_path = tmp.name

image, pred = segment(model, image_path)


# ----------------------------------------------------------
# Show the results: three pictures side by side, then the lung area
# ----------------------------------------------------------
# The arrays are (x, y): .T turns them into (row, column), as images are drawn.
overlay = np.stack([image, image, image], axis=-1)                       # grey image in RGB
overlay[pred == 1] = 0.6 * overlay[pred == 1] + 0.4 * np.array([1.0, 0.0, 0.0])   # lungs in red

col1, col2, col3 = st.columns(3)
with col1:
    st.image(image.T, caption="Input", clamp=True)
with col2:
    st.image(pred.T.astype(float), caption="Predicted mask")
with col3:
    st.image(overlay.transpose(1, 0, 2), caption="Overlay", clamp=True)

st.metric("Lung area in this slice", f"{lung_area_cm2(pred, image_path):.1f} cm²")
