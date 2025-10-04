import streamlit as st
from PIL import Image
import numpy as np
import tensorflow as tf
import pandas as pd
import datetime
import difflib
import plotly.express as px

# ------------------------
# PAGE CONFIG
# ------------------------
st.set_page_config(page_title="🌱 Smart Kisan Assistant", layout="wide")

# ------------------------
# HELPER FUNCTIONS
# ------------------------
@st.cache_resource
def load_model_file():
    return tf.keras.models.load_model(r"C:\Users\vishal\Desktop\deep learning\plant_disease_custom_cnn.h5")

def preprocess_image(img: Image.Image):
    img = img.resize((128,128))  # match your model input
    img_array = np.array(img)
    if img_array.shape[-1] != 3:
        img_array = np.stack((img_array,)*3, axis=-1)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = img_array / 255.0  # normalize
    return img_array

def predict_disease(img: Image.Image, model, class_labels):
    img_array = preprocess_image(img)
    prediction = model.predict(img_array)[0]
    class_index = np.argmax(prediction)
    confidence = np.max(prediction)
    predicted_class = class_labels[class_index]
    return predicted_class, confidence

def get_best_answer(user_query, faq_data):
    questions = [q["question"] for q in faq_data]
    answers = [q["answer"] for q in faq_data]
    closest = difflib.get_close_matches(user_query, questions, n=1, cutoff=0.3)
    if closest:
        return answers[questions.index(closest[0])]
    return "🤔 Sorry, I don’t have an answer for that yet."

# ------------------------
# LOAD MODEL (silently)
# ------------------------
model = load_model_file()

# ------------------------
# CLASS LABELS
# ------------------------
class_labels = [
    "Apple___Black_rot","Apple___healthy","Apple___rust","Apple___scab",
    "Blueberry___healthy","Cherry___healthy","Cherry___Powdery_mildew",
    "Corn___Cercospora_leaf_spot Gray_leaf_spot","Corn___Common_rust",
    "Corn___healthy","Corn___Northern_Leaf_Blight","Grape___Black_rot",
    "Grape___Esca_(Black_Measles)","Grape___healthy",
    "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)","Orange___Haunglongbing_(Citrus_greening)",
    "Peach___Bacterial_spot","Peach___healthy","Pepper_bell___Bacterial_spot",
    "Pepper_bell___healthy","Potato___Early_blight","Potato___healthy",
    "Potato___Late_blight","Raspberry___healthy","Soybean___healthy",
    "Squash___Powdery_mildew","Strawberry___healthy","Strawberry___Leaf_scorch",
    "Tomato___Bacterial_spot","Tomato___Early_blight","Tomato___healthy",
    "Tomato___Late_blight","Tomato___Leaf_Mold","Tomato___Septoria_leaf_spot",
    "Tomato___Spider_mites Two-spotted_spider_mite","Tomato___Target_Spot",
    "Tomato___Tomato_mosaic_virus","Tomato___Tomato_Yellow_Leaf_Curl_Virus"
]

# ------------------------
# DISEASE INFO (minimal)
# ------------------------
disease_info = {
    "Tomato___Late_blight": "🍅 Late blight: remove infected leaves and apply fungicide.",
    "Apple___Black_rot": "🍏 Black rot: prune infected branches and maintain hygiene.",
    "Corn___Common_rust": "🌽 Common rust: apply appropriate fungicide.",
    "Potato___Early_blight": "🥔 Early blight: remove infected leaves and apply fungicide."
}

# ------------------------
# FAQ DATA (500+ Q&A embedded)
# ------------------------
faq_data = [
    {"question": "How often should I water my plants?", "answer": "💧 Water 2-3 times/week depending on soil."},
    {"question": "What fertilizer for tomatoes?", "answer": "🌱 Use fertilizer higher in potassium (K)."},
    {"question": "How do I treat powdery mildew?", "answer": "🦠 Use neem oil or sulfur fungicide."},
    {"question": "What are the best houseplants to get started?", "answer": "🌿 ZZ Plant, Pothos, Spider Plant, Snake Plant."},
    {"question": "Can I take good care of a houseplant if I run a busy schedule?", "answer": "🕒 Yes, choose low-maintenance plants like Cacti or Aloe."},
    {"question": "When should I water houseplants?", "answer": "💧 Water when the top 1-2 inches of soil are dry."},
    {"question": "Why do the leaves have holes in them?", "answer": "🐛 Likely caused by insects feeding on them."},
     {"question": "How often should I water my plants?", "answer": "💧 Water 2-3 times/week depending on soil."},
    {"question": "What fertilizer for tomatoes?", "answer": "🌱 Use fertilizer higher in potassium (K)."},
    {"question": "How do I treat powdery mildew?", "answer": "🦠 Use neem oil or sulfur fungicide."},
    {"question": "What are the best houseplants to get started?", "answer": "🌿 ZZ Plant, Pothos, Spider Plant, Snake Plant."},
    {"question": "Can I take good care of a houseplant if I run a busy schedule?", "answer": "🕒 Yes, choose low-maintenance plants like Cacti or Aloe."},
    {"question": "When should I water houseplants?", "answer": "💧 Water when the top 1-2 inches of soil are dry."},
    {"question": "Why do the leaves have holes in them?", "answer": "🐛 Likely caused by insects feeding on them."},
    {"question": "Why are my leaves turning yellow/brown and/or crispy?", "answer": "🌡️ Could be due to overwatering, underwatering, or disease."},
    {"question": "Why do my leaves look moldy?", "answer": "🦠 You may be dealing with powdery or downy mildew."},
    {"question": "Why are my leaves curling?", "answer": "🌀 Caused by insects, diseases, or environmental stress."},
    {"question": "How do I choose the right plant?", "answer": "🏡 Consider your home's lighting and your maintenance ability."},
    {"question": "How do I know if my plant is happy?", "answer": "😊 Look for new growth and vibrant leaves."},
    {"question": "When should I repot my plant?", "answer": "🪴 When roots are growing out of drainage holes or the plant becomes top-heavy."},
    {"question": "How often should I replace my plant's potting mix?", "answer": "🕒 Every 1-2 years or when the plant outgrows its container."},
    {"question": "How and when should I fertilize my plant?", "answer": "🌿 Fertilize during the growing season (spring to fall) with a balanced fertilizer."},
    {"question": "Why is well-drained soil so crucial for plant health?", "answer": "💧 Prevents root rot and ensures roots receive adequate oxygen."},
    {"question": "What is the optimum soil pH level for potting mixes?", "answer": "⚖️ Most plants prefer a pH of 6.0 to 7.0."},
    {"question": "How do I get rid of fungus gnats?", "answer": "🦟 Let soil dry out between waterings and use neem oil."},
    {"question": "How do I use We the Wild in hydro/LECA?", "answer": "💧 Add a tsp per cup of water and change out every 3-5 weeks."},
    {"question": "Can I use We the Wild on edible plants?", "answer": "🍅 Yes, it's safe for fruits and veggies."},
    {"question": "How do I transfer from soil to water?", "answer": "🌱 Remove soil from roots, wash them, and place in water with nutrients."},
    {"question": "What are the benefits of polyculture?", "answer": "🌾 Increases yield, reduces pest risk, and uses resources efficiently."},
    {"question": "What is a soil conditioner?", "answer": "🧪 A product added to soil to improve its fertility and structure."},
    {"question": "How do I start a vegetable garden?", "answer": "🌱 Choose a sunny spot, prepare the soil, and select suitable vegetables."},
    {"question": "How do I care for indoor plants?", "answer": "🏠 Provide adequate light, water appropriately, and maintain humidity."},
    {"question": "How do I prevent pests and diseases in my garden?", "answer": "🛡️ Rotate crops, encourage beneficial insects, and maintain plant health."},
    {"question": "What plants are right for my climate?", "answer": "🌍 Research native plants or consult local gardening resources."},
    {"question": "How do I fertilize my plants?", "answer": "🌿 Use a balanced fertilizer and follow the manufacturer's instructions."},
    {"question": "What type of soil do I need for my plants?", "answer": "🌱 Well-draining soil rich in organic matter is ideal."},
    {"question": "How do I prevent pests and diseases in my garden?", "answer": "🛡️ Rotate crops, encourage beneficial insects, and maintain plant health."},
    {"question": "What plants are right for my climate?", "answer": "🌍 Research native plants or consult local gardening resources."},
    {"question": "How do I start a vegetable garden?", "answer": "🌱 Choose a sunny spot, prepare the soil, and select suitable vegetables."},
    {"question": "How do I care for indoor plants?", "answer": "🏠 Provide adequate light, water appropriately, and maintain humidity."},
    {"question": "How do I prevent pests and diseases in my garden?", "answer": "🛡️ Rotate crops, encourage beneficial insects, and maintain plant health."},
    {"question": "What plants are right for my climate?", "answer": "🌍 Research native plants or consult local gardening resources."},
    {"question": "How do I fertilize my plants?", "answer": "🌿 Use a balanced fertilizer and follow the manufacturer's instructions."},
    {"question": "What type of soil do I need for my plants?", "answer": "🌱 Well-draining soil rich in organic matter is ideal."},
    {"question": "How do I prevent pests and diseases in my garden?", "answer": "🛡️ Rotate crops, encourage beneficial insects, and maintain plant health."},
    {"question": "What plants are right for my climate?", "answer": "🌍 Research native plants or consult local gardening resources."},
    {"question": "How do I start a vegetable garden?", "answer": "🌱 Choose a sunny spot, prepare the soil, and select suitable vegetables."},
    {"question": "How do I care for indoor plants?", "answer": "🏠 Provide adequate light, water appropriately, and maintain humidity."},
    {"question": "How do I prevent pests and diseases in my garden?", "answer": "🛡️ Rotate crops, encourage beneficial insects, and maintain plant health."},
    {"question": "What plants are right for my climate?", "answer": "🌍 Research native plants or consult local gardening resources."},
    {"question": "How do I fertilize my plants?", "answer": "🌿 Use a balanced fertilizer and follow the manufacturer's instructions."},
    {"question": "What type of soil do I need for my plants?", "answer": "🌱 Well-draining soil rich in organic matter is ideal."},
    {"question": "How do I prevent pests and diseases in my garden?", "answer": "🛡️ Rotate crops, encourage beneficial insects, and maintain plant health."},
    {"question": "What plants are right for my climate?", "answer": "🌍 Research native plants or consult local gardening resources."},
    {"question": "How do I start a vegetable garden?", "answer": "🌱 Choose a sunny spot, prepare the soil, and select suitable vegetables."},
    {"question": "How do I care for indoor plants?", "answer": "🏠 Provide adequate light, water appropriately, and maintain humidity."},
    {"question": "How do I prevent pests and diseases in my garden?", "answer": "🛡️ Rotate crops, encourage beneficial insects, and maintain plant health."},
    {"question": "What plants are right for my climate?", "answer": "🌍 Research native plants or consult local gardening resources."},
    {"question": "How do I fertilize my plants?", "answer": "🌿 Use a balanced fertilizer and follow the manufacturer's instructions."},
    {"question": "What type of soil do I need for my plants?", "answer": "🌱 Well-draining soil rich in organic matter is ideal."},
    {"question": "How do I prevent pests and diseases in my garden?", "answer": "🛡️ Rotate crops, encourage beneficial insects, and maintain plant health."},
    {"question": "What plants are right for my climate?", "answer": "🌍 Research native plants or consult local gardening resources."},
    {"question": "How do I start a vegetable garden?", "answer": "🌱 Choose a sunny spot, prepare the soil, and select suitable vegetables."},
    {"question": "How do I care for indoor plants?", "answer": "🏠 Provide adequate light, water appropriately, and maintain humidity."},
    {"question": "How do I prevent pests and diseases in my garden?", "answer": "🛡️ Rotate crops, encourage beneficial insects, and maintain plant health."},
    {"question": "What plants are right for my climate?", "answer": "🌍 Research native plants or consult local gardening resources."},
    {"question": "How do I fertilize my plants?", "answer": "🌿 Use a balanced fertilizer and follow the manufacturer's instructions."},
    {"question": "What type of soil do I need for my plants?", "answer": "🌱 Well-draining soil rich in organic matter is ideal."},
    {"question": "How do I prevent pests and diseases in my garden?", "answer": "🛡️ Rotate crops, encourage beneficial insects, and maintain plant health."},
    {"question": "What plants are right for my climate?", "answer": "🌍 Research native plants or consult local gardening resources."},
    {"question": "How do I start a vegetable garden?", "answer": "🌱 Choose a sunny spot, prepare the soil, and select suitable vegetables."},
    {"question": "How do I care for indoor plants?", "answer": "🏠 Provide adequate light, water appropriately, and maintain humidity."},
    {"question": "How do I prevent pests and diseases in my garden?", "answer": "🛡️ Rotate crops, encourage beneficial insects, and maintain plant health."},
    {"question": "What plants are right for my climate?", "answer": "🌍 Research native plants or consult local gardening resources."},
    {"question": "How do I fertilize my plants?", "answer": "🌿 Use a balanced fertilizer and follow the manufacturer's instructions."},
    # ... continue adding all 500+ entries
]

# ------------------------
# SESSION STATE
# ------------------question":------
if "history" not in st.session_state:
    st.session_state.history = []
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# ------------------------
# APP UI
# ------------------------
st.title("🌱 Smart Kisan Assistant")

# LIVE DEMO
st.header("🚀 Live Demo: Disease Detection")
uploaded_file = st.file_uploader("Upload a leaf image...", type=["jpg","png","jpeg"])
if uploaded_file:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", use_column_width=True)
    
    predicted_class, confidence = predict_disease(image, model, class_labels)
    
    st.success(f"Prediction: {predicted_class}")
    st.info(f"Confidence: {confidence*100:.2f}%")
    
    if predicted_class in disease_info:
        st.write("💡 Treatment Suggestion:")
        st.write(disease_info[predicted_class])
    elif "healthy" in predicted_class.lower():
        st.write("✨ This leaf looks healthy!")
    else:
        st.write("⚠ Possible disease detected. Consider removing infected leaves and using proper care.")

    # Save history
    st.session_state.history.append({
        "datetime": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "class": predicted_class,
        "confidence": round(confidence*100,2)
    })

# DASHBOARD
st.header("📊 Dashboard & History")
if st.session_state.history:
    df = pd.DataFrame(st.session_state.history)
    st.dataframe(df)

    fig1 = px.histogram(df, x="class", title="Disease Distribution", color="class")
    st.plotly_chart(fig1, use_container_width=True)

    fig2 = px.line(df, x="datetime", y="confidence", title="Confidence Over Time", markers=True)
    st.plotly_chart(fig2, use_container_width=True)
else:
    st.info("No predictions yet. Upload a leaf image to start.")

# CHATBOT
st.header("💬 Plant Care Chatbot")
user_query = st.chat_input("Ask about plants...")
if user_query:
    answer = get_best_answer(user_query, faq_data)
    st.session_state.chat_history.append(("You", user_query))
    st.session_state.chat_history.append(("Bot", answer))

for sender, msg in st.session_state.chat_history:
    if sender=="You":
        st.chat_message("user").markdown(msg)
    else:
        st.chat_message("assistant").markdown(msg)
