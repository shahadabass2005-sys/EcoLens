import streamlit as st
import tensorflow as tf
import numpy as np
import pandas as pd
import plotly.express as px
from PIL import Image


# ==================================================
# Page Configuration
# ==================================================

st.set_page_config(
    page_title="EcoLens - AI Trash Classifier",
    page_icon="♻️",
    layout="centered"
)


# ==================================================
# Session State Initialization
# ==================================================

if "total_scans" not in st.session_state:
    st.session_state.total_scans = 0

if "co2_saved" not in st.session_state:
    st.session_state.co2_saved = 0.0

if "history" not in st.session_state:
    st.session_state.history = {
        "plastic": 0,
        "paper": 0,
        "glass": 0,
        "metal": 0,
        "cardboard": 0,
        "trash": 0
    }


# ==================================================
# Environmental Impact Data
# ==================================================

CO2_FACTORS = {
    "plastic": 0.10,
    "paper": 0.05,
    "glass": 0.30,
    "metal": 0.50,
    "cardboard": 0.15,
    "trash": 0.00
}

tips = {
    "plastic": "♻️ Place this item in the plastic recycling bin.",
    "paper": "📄 Place this item in the paper recycling bin.",
    "glass": "🍾 Place this item in the glass recycling container.",
    "metal": "🥫 Place this item in the metal recycling bin.",
    "cardboard": "📦 Flatten the cardboard before recycling.",
    "trash": "🗑️ Dispose of this item in the general waste bin."
}

facts = {
    "plastic": "🌍 Plastic can take hundreds of years to decompose.",
    "paper": "🌍 Paper is one of the most recycled materials worldwide.",
    "glass": "🌍 Glass can be recycled endlessly without losing quality.",
    "metal": "🌍 Recycling metal saves large amounts of energy.",
    "cardboard": "🌍 Cardboard is highly recyclable and biodegradable.",
    "trash": "🌍 Reducing waste helps protect the environment."
}


# ==================================================
# Load Model
# ==================================================

@st.cache_resource
def load_my_model():
    return tf.keras.models.load_model("trash_model.keras")


model = load_my_model()

class_names = [
    "cardboard",
    "glass",
    "metal",
    "paper",
    "plastic",
    "trash"
]


# ==================================================
# Sidebar Dashboard
# ==================================================

st.sidebar.title("♻️ EcoLens Dashboard")
st.sidebar.write("Track your real-time environmental impact.")

st.sidebar.markdown("### 📈 Your Stats")

st.sidebar.metric(
    label="Total Items Scanned",
    value=st.session_state.total_scans
)

st.sidebar.metric(
    label="Total CO₂ Saved",
    value=f"{st.session_state.co2_saved:.2f} kg"
)

if st.session_state.total_scans > 0:

    st.sidebar.markdown("---")
    st.sidebar.markdown("### 📊 Recycled Distribution")

    history_df = pd.DataFrame({
        "Category": list(st.session_state.history.keys()),
        "Count": list(st.session_state.history.values())
    })

    history_df = history_df[history_df["Count"] > 0]

    mini_fig = px.pie(
        history_df,
        values="Count",
        names="Category",
        hole=0.4,
        color_discrete_sequence=px.colors.sequential.Darkmint
    )

    mini_fig.update_layout(
        showlegend=False,
        margin=dict(l=10, r=10, t=10, b=10),
        height=180
    )

    st.sidebar.plotly_chart(
        mini_fig,
        use_container_width=True
    )


# ==================================================
# Main Interface
# ==================================================

st.title("♻️ AI Trash Classifier")

st.write(
    "Scan your waste to identify its category and log your impact!"
)

source = st.radio(
    "Select Input Method:",
    ("Use Live Camera", "Upload File"),
    horizontal=True
)

uploaded_file = None

if source == "Upload File":

    uploaded_file = st.file_uploader(
        "Choose an image file",
        type=["jpg", "jpeg", "png"]
    )

else:

    uploaded_file = st.camera_input(
        "Capture a live photo of the item"
    )


# ==================================================
# Prediction Section
# ==================================================

if uploaded_file is not None:

    image = Image.open(uploaded_file)

    st.image(
        image,
        caption="Target Waste Item",
        use_container_width=True
    )

    if image.mode != "RGB":
        image = image.convert("RGB")

    image_resized = image.resize((224, 224))

    img_array = np.array(image_resized)
    img_array = np.expand_dims(img_array, axis=0)

    with st.spinner("Analyzing material..."):
        prediction = model.predict(img_array)

    predicted_index = np.argmax(prediction)
    predicted_class = class_names[predicted_index]
    confidence = np.max(prediction) * 100

    st.markdown("### 📊 Classification Result")


    # ==============================================
    # Confidence Check
    # ==============================================

    if confidence < 60:

        st.warning(
            f"⚠️ Low confidence ({confidence:.1f}%) "
            f"— Try a clearer image or better lighting."
        )

    else:

        st.success(
            f"Prediction: **{predicted_class.upper()}** "
            f"({confidence:.2f}% Confidence)"
        )


        # ==========================================
        # Eco Action Button
        # ==========================================

        st.markdown("#### 🎯 Eco Action")

        if st.button(
            "➕ Log this Item to my Scorecard",
            use_container_width=True,
            type="primary"
        ):

            st.session_state.total_scans += 1
            st.session_state.co2_saved += CO2_FACTORS[predicted_class]
            st.session_state.history[predicted_class] += 1

            st.toast(
                f"Successfully added! "
                f"+{CO2_FACTORS[predicted_class]} kg CO₂ saved.",
                icon="🚀"
            )

        st.markdown("---")


        # ==========================================
        # Top Predictions
        # ==========================================

        st.subheader("🏆 Top Predictions")

        top_3 = np.argsort(prediction[0])[-3:][::-1]

        for i in top_3:
            st.write(
                f"**{class_names[i]}** : "
                f"{prediction[0][i] * 100:.2f}%"
            )

        st.markdown("---")


        # ==========================================
        # Confidence Chart
        # ==========================================

        df = pd.DataFrame({
            "Class": class_names,
            "Confidence": prediction[0] * 100
        })

        fig = px.bar(
            df,
            x="Class",
            y="Confidence",
            title="Prediction Confidence Breakdown",
            text=df["Confidence"].apply(
                lambda x: f"{x:.1f}%"
            ),
            color="Confidence",
            color_continuous_scale="Viridis"
        )

        fig.update_layout(
            height=300,
            margin=dict(
                l=10,
                r=10,
                t=30,
                b=10
            )
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        st.markdown("---")


        # ==========================================
        # Tips & Facts
        # ==========================================

        col1, col2 = st.columns(2)

        with col1:
            st.subheader("♻️ Recycling Tip")
            st.info(tips[predicted_class])

        with col2:
            st.subheader("🌍 Environmental Fact")
            st.success(facts[predicted_class])