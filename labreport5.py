
import streamlit as st
import torch
import torch.nn.functional as F
from torchvision import models, transforms
from PIL import Image
import requests
import json
from io import BytesIO
import pandas as pd
import numpy as np

# -----------------------------
# 1. Page config
# -----------------------------
st.set_page_config(
    page_title="Image Classification with PyTorch & Streamlit",
    page_icon="",
    layout="centered"
)

st.title("Simple Image Classification Web App")
st.write("Using **PyTorch ResNet-18 (pretrained on ImageNet)** + Streamlit")

# -----------------------------
# 2. Configure CPU
# -----------------------------
device = torch.device("cpu")

# -----------------------------
# 3. Utility: Load labels
# -----------------------------
@st.cache_data
def load_imagenet_labels():
    """
    Load ImageNet class labels from pretrained weights.
    """
    weights = models.ResNet18_Weights.DEFAULT
    labels = weights.meta["categories"]
    return labels

# -----------------------------
# 4. Utility: Load model
# -----------------------------
@st.cache_resource
def load_model():
    weights = models.ResNet18_Weights.DEFAULT
    model = models.resnet18(weights=weights)
    model.to(device)
    model.eval()
    return model

labels = load_imagenet_labels()
model = load_model()

# -----------------------------
# 5. Define transforms
# -----------------------------
weights = models.ResNet18_Weights.DEFAULT
preprocess = weights.transforms()

# -----------------------------
# 6. File uploader
# -----------------------------
uploaded_file = st.file_uploader(
    "Upload an image (jpg/png)",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    # Display original image
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", use_container_width=True)

    # -----------------------------
    # 7. Preprocess image
    # -----------------------------
    input_tensor = preprocess(image)
    input_batch = input_tensor.unsqueeze(0)  # shape: [1, 3, 224, 224]

    # Move to CPU
    input_batch = input_batch.to(device)

    # Perform prediction without gradient computation
    with torch.no_grad():
        outputs = model(input_batch)
        probabilities = F.softmax(outputs[0], dim=0)

    # -----------------------------
    # 8. Detailed Process Path
    # -----------------------------
    with st.expander("Show the process path for this image"):

        # 1. Input image information
        image_array = np.array(image)

        height, width, channels = image_array.shape

        st.write(
            f"**1. Input image (pixels)** - array of shape "
            f"`({height}, {width}, {channels})` (H, W, C), "
            f"`{image_array.dtype}` values from "
            f"`{image_array.min()}` to `{image_array.max()}`."
        )

        # 2. Preprocessing information
        st.write(
            "**2. Preprocessing** - resize shortest side to 256, "
            "centre-crop 224x224, scale to [0, 1], "
            "normalise with ImageNet mean/std."
        )

        st.write(
            f"**3. Tensor** - shape `{tuple(input_tensor.shape)}` "
            f"(C, H, W); after adding the batch dimension "
            f"`{tuple(input_batch.shape)}`."
        )

        # 4. ResNet18 information
        st.write(
            f"**4. ResNet-18 (CNN)** - convolution and residual "
            f"blocks extract visual features. The final fully "
            f"connected layer produces `{outputs.shape[1]}` "
            f"class scores (logits)."
        )

        # 5. Softmax information
        st.write(
            "**5. Softmax** - converts the 1,000 class scores "
            f"into probabilities that sum to "
            f"{probabilities.sum().item():.4f}."
        )

        # 6. Top-5 information
        st.write(
            "**6. Top-5** - the five most probable ImageNet "
            "classes are reported."
        )

        st.divider()

        # Pixel values and mean intensity
        col1, col2 = st.columns(2)

        with col1:
            st.write(
                "**Top-left 5x5 pixel values of the "
                "red channel (0-255):**"
            )

            red_pixels = image_array[:5, :5, 0]

            pixel_df = pd.DataFrame(
                red_pixels,
                index=range(5),
                columns=range(5)
            )

            st.dataframe(pixel_df)

        with col2:
            st.write("**Mean intensity per channel:**")

            mean_rgb = image_array.mean(axis=(0, 1))

            mean_df = pd.DataFrame({
                "Channel": ["R", "G", "B"],
                "Mean (0-255)": [
                    round(mean_rgb[0], 2),
                    round(mean_rgb[1], 2),
                    round(mean_rgb[2], 2)
                ]
            })

            st.dataframe(mean_df, hide_index=True)

    # -----------------------------
    # 9. Get top-5 predictions
    # -----------------------------
    top5_prob, top5_catid = torch.topk(probabilities, 5)

    top5_prob = top5_prob.tolist()
    top5_catid = top5_catid.tolist()

    # -----------------------------
    # 10. Display Top-5 predictions
    # -----------------------------
    st.subheader("🔍 Top-5 Predictions")

    for i in range(len(top5_prob)):
        st.write(
            f"**{labels[top5_catid[i]]}** — "
            f"probability: {top5_prob[i]:.4f}"
        )

    # -----------------------------
    # 11. Show as table
    # -----------------------------
    st.write("### 📊 Predictions Table")

    df = pd.DataFrame({
        "Rank": [1, 2, 3, 4, 5],
        "Label": [labels[idx] for idx in top5_catid],
        "Probability": top5_prob
    })

    st.dataframe(
        df,
        use_container_width=True,
        hide_index=True
    )

    # -----------------------------
    # 12. Classification Confidence Level
    # -----------------------------
    st.write("### 🎯 Classification Confidence Level")

    highest_probability = top5_prob[0] * 100

    st.metric(
        label="Highest Prediction Probability",
        value=f"{highest_probability:.2f}%"
    )

    st.write(
        f"The highest prediction is **{labels[top5_catid[0]]}** "
        f"with a probability of **{highest_probability:.2f}%**."
    )

    st.caption(
        "Note: Prediction probability represents the model's "
        "confidence score, not actual classification accuracy."
    )

    # -----------------------------
    # 13. Visualize prediction probabilities
    # -----------------------------
    st.write("### 📈 Prediction Probability Chart")

    chart_df = df.set_index("Label")[["Probability"]]

    st.bar_chart(
        chart_df,
        use_container_width=True
    )

    # -----------------------------
    # 14. Process Summary
    # -----------------------------
    st.write("### ⚙️ Classification Process Summary")

    st.success(
        "Image classification completed successfully using "
        "pretrained ResNet18 with CPU execution."
    )

else:
    st.info("👆 Please upload an image to start.")