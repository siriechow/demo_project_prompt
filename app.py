import streamlit as st
import cv2
import numpy as np
from PIL import Image

# App configuration
st.set_page_config(page_title="Human Face Identification", layout="centered")

st.title("🧑 Human Face Identification App")
st.markdown("Upload an image and adjust parameters to detect **human faces**.")

# Sidebar controls
st.sidebar.header("Detection Parameters")

scale_factor = st.sidebar.slider(
    "Scale Factor (Image Pyramid Reduction)",
    min_value=1.05,
    max_value=1.5,
    value=1.1,
    step=0.05
)

min_neighbors = st.sidebar.slider(
    "Min Neighbors (Detection Accuracy)",
    min_value=1,
    max_value=10,
    value=5
)

# Load Haar Cascade for face detection
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

# Image upload
uploaded_file = st.file_uploader(
    "📤 Upload an Image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:
    # Read and display original image
    image = Image.open(uploaded_file).convert("RGB")
    st.subheader("📷 Original Image Preview")
    st.image(image, use_column_width=True)

    # Convert to OpenCV format
    image_np = np.array(image)
    gray = cv2.cvtColor(image_np, cv2.COLOR_RGB2GRAY)

    # Face detection
    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=scale_factor,
        minNeighbors=min_neighbors,
        minSize=(30, 30)
    )

    # Draw bounding boxes
    for (x, y, w, h) in faces:
        cv2.rectangle(image_np, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.putText(
            image_np,
            "Human face identified",
            (x, y - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2
        )

    # Display result
    st.subheader("✅ Detection Result")
    st.image(image_np, use_column_width=True)

    st.success(f"Number of human faces identified: {len(faces)}")

else:
    st.info("👆 Please upload an image to begin face detection.")
