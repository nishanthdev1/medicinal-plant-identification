import streamlit as st
import torch
import torchvision.transforms as transforms
from PIL import Image
import google.generativeai as genai
import json
import os
import re
from io import BytesIO

# Configure Gemini API
genai.configure(api_key="AIzaSyBNUOj44fUor7rpwQfFCaLmEaqktx9Z3lk")
gemini_model = genai.GenerativeModel("gemini-2.5-flash-lite")

# Load Trained Model
import torch
import torchvision.models as models

@st.cache_resource
def load_model():
    # Define the model architecture (must match trained model)
    model = models.resnet18(pretrained=True)
    num_features = model.fc.in_features
    model.fc = torch.nn.Linear(num_features, 120)  # 8 classes (adjust based on dataset)

    # Load trained weights
    model.load_state_dict(torch.load("medicinal_classification.pth", map_location=torch.device("cpu")))
    model.eval()  # Set model to evaluation mode
    
    return model

model = load_model()

# Function to load classes from text file
def load_classes_from_txt(file_path="plant_classes.txt"):
    with open(file_path, "r") as file:
        classes = [line.strip() for line in file.readlines()]
    return classes
classes = load_classes_from_txt()
num_classes = len(classes)
print(num_classes)

# Define Transformations (Same as used during training)
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])

# Helper function to extract text sections
def extract_between(text, start_marker, end_marker=None):
    if end_marker:
        pattern = fr"{re.escape(start_marker)}(.*?)(?={re.escape(end_marker)})"
    else:
        pattern = fr"{re.escape(start_marker)}(.*)$"

    match = re.search(pattern, text, re.DOTALL)
    extracted = match.group(1).strip() if match else "Unknown"

    # Strip out leading numbering (like '2. ' or '3. ') if it appears at the start of a line
    extracted = re.sub(r"^\d+\.\s*", "", extracted, flags=re.MULTILINE)
    return extracted

# Function to display plant information
def display_plant_info(culinary, medicinal, research, age_limit):
    st.subheader("📖 Plant Information")

    with st.expander("🍲 Culinary Uses", expanded=True):
        st.write(culinary if culinary != "Unknown" else "No information available.")

    with st.expander("🩺 Medicinal Properties", expanded=True):
        st.write(medicinal if medicinal != "Unknown" else "No information available.")

    with st.expander("🔬 Contribution to Medical Research", expanded=True):
        st.write(research if research != "Unknown" else "No information available.")

    with st.expander("🌱 Age Limit of the Plant", expanded=True):
        st.write(age_limit if age_limit != "Unknown" else "No information available.")


# Streamlit UI
st.title("🌿 Plant Identification System")
st.write("Upload an image of a plant, and the system will classify it and provide details.")

uploaded_file = st.file_uploader("Upload an image...", type=["jpg", "png", "jpeg"])

if uploaded_file:
    image = Image.open(uploaded_file)
    st.image(image, caption="Uploaded Image")
    
    # Preprocess Image
    image_tensor = transform(image).unsqueeze(0)  # Add batch dimension
    
    with torch.no_grad():
        outputs = model(image_tensor)
        _, predicted_class = torch.max(outputs, 1)
        
        # Calculate the confidence score (not displaying, but keeping for low confidence warning)
        confidence = torch.max(torch.nn.functional.softmax(outputs, dim=1)).item()
        
        # Get prediction regardless of confidence
        plant_name = classes[predicted_class.item()]
        
        # Display result
        st.success(f"🌱 Identified Plant: **{plant_name}**")
        
        # Warning if confidence is very low
        if confidence < 0.3:
            st.warning("⚠️ Warning: Low confidence prediction. Please verify the identification from other sources.")

    # If the model fails, use Gemini API to detect the plant
    if not plant_name or plant_name not in classes:
        st.warning("⚠️ This plant is not in the dataset! Trying to identify using Gemini AI...")

        # Convert image to bytes
        img_pil = Image.open(BytesIO(uploaded_file.getvalue()))
        
        # Gemini Vision API Call for plant identification
        vision_prompt = "Identify this plant and provide its name and only give name as output."
        response = gemini_model.generate_content([vision_prompt, img_pil])
        
        try:
            plant_name = response.text.strip()
            st.success(f"🌱 Gemini Identified Plant: **{plant_name}**")
        except:
            st.error("Gemini AI could not identify the plant. Please try another image.")
            plant_name = "Unknown"

    # Generate plant details from Gemini if plant is identified
    if plant_name != "Unknown":
        prompt = f"""
        Provide the following details about {plant_name}, keep it in given below format only:
        1. Culinary Uses
        2. Medicinal Properties
        3. Contribution to Medical Research
        4. Age Limit of the Plant
        """
        response = gemini_model.generate_content(prompt)
        response_text = response._result.candidates[0].content.parts[0].text
        print(response_text)

        culinary = extract_between(response_text, "1.", "2.")
        medicinal = extract_between(response_text, "2.", "3.")
        research = extract_between(response_text, "3.", "4.")
        age_limit = extract_between(response_text, "4.")

        # Display extracted information in Streamlit (only once)
        display_plant_info(culinary, medicinal, research, age_limit)


# import streamlit as st
# import torch
# import torchvision.transforms as transforms
# from PIL import Image
# import google.generativeai as genai
# import os
# import re
# import time
# from io import BytesIO
# import torchvision.models as modelss

# # Configure Gemini API - Switch to gemini-1.5-flash (1500 req/day free tier)
# genai.configure(api_key="AIzaSyBNUOj44fUor7rpwQfFCaLmEaqktx9Z3lk")
# gemini_model = genai.GenerativeModel("gemini-2.5-flash-lite")  # ✅ CHANGED FROM gemini-2.5-flash

# @st.cache_resource
# def load_model():
#     model = models.resnet18(pretrained=True)
#     num_features = model.fc.in_features
#     model.fc = torch.nn.Linear(num_features, 120)
#     model.load_state_dict(torch.load("medicinal_classification.pth", map_location=torch.device("cpu")))
#     model.eval()
#     return model

# model = load_model()

# def load_classes_from_txt(file_path="plant_classes.txt"):
#     with open(file_path, "r") as file:
#         classes = [line.strip() for line in file.readlines()]
#     return classes

# classes = load_classes_from_txt()

# transform = transforms.Compose([
#     transforms.Resize((224, 224)),
#     transforms.ToTensor()
# ])

# # ✅ Retry wrapper to handle rate limits gracefully
# def call_gemini_with_retry(prompt, retries=3, base_delay=45):
#     for attempt in range(retries):
#         try:
#             response = gemini_model.generate_content(prompt)
#             return response
#         except Exception as e:
#             if "429" in str(e):
#                 if attempt < retries - 1:
#                     wait = base_delay * (attempt + 1)
#                     st.warning(f"⏳ Rate limit hit. Retrying in {wait} seconds... (attempt {attempt+1}/{retries})")
#                     time.sleep(wait)
#                 else:
#                     st.error("❌ Rate limit exceeded after all retries. Please wait a few minutes and try again.")
#                     return None
#             else:
#                 st.error(f"❌ Gemini API error: {str(e)}")
#                 return None

# def extract_between(text, start_marker, end_marker=None):
#     if end_marker:
#         pattern = fr"{re.escape(start_marker)}(.*?)(?={re.escape(end_marker)})"
#     else:
#         pattern = fr"{re.escape(start_marker)}(.*)$"
#     match = re.search(pattern, text, re.DOTALL)
#     extracted = match.group(1).strip() if match else "Unknown"
#     extracted = re.sub(r"^\d+\.\s*", "", extracted, flags=re.MULTILINE)
#     return extracted

# def display_plant_info(culinary, medicinal, research, age_limit):
#     st.subheader("📖 Plant Information")
#     with st.expander("🍲 Culinary Uses", expanded=True):
#         st.write(culinary if culinary != "Unknown" else "No information available.")
#     with st.expander("🩺 Medicinal Properties", expanded=True):
#         st.write(medicinal if medicinal != "Unknown" else "No information available.")
#     with st.expander("🔬 Contribution to Medical Research", expanded=True):
#         st.write(research if research != "Unknown" else "No information available.")
#     with st.expander("🌱 Age Limit of the Plant", expanded=True):
#         st.write(age_limit if age_limit != "Unknown" else "No information available.")

# # Streamlit UI
# st.title("🌿 Plant Identification System")
# st.write("Upload an image of a plant, and the system will classify it and provide details.")

# uploaded_file = st.file_uploader("Upload an image...", type=["jpg", "png", "jpeg"])

# if uploaded_file:
#     image = Image.open(uploaded_file)
#     st.image(image, caption="Uploaded Image")

#     image_tensor = transform(image).unsqueeze(0)

#     with torch.no_grad():
#         outputs = model(image_tensor)
#         _, predicted_class = torch.max(outputs, 1)
#         confidence = torch.max(torch.nn.functional.softmax(outputs, dim=1)).item()
#         plant_name = classes[predicted_class.item()]
#         st.success(f"🌱 Identified Plant: **{plant_name}**")
#         if confidence < 0.3:
#             st.warning("⚠️ Low confidence prediction. Please verify from other sources.")

#     # Fallback to Gemini vision if not in classes
#     if not plant_name or plant_name not in classes:
#         st.warning("⚠️ Plant not in dataset! Trying Gemini AI...")
#         img_pil = Image.open(BytesIO(uploaded_file.getvalue()))

#         # ✅ COMBINED into ONE API call (identify + details together)
#         combined_prompt = f"""
#         Identify this plant and provide details in EXACTLY this format:

#         Plant Name: [name here]

#         1. Culinary Uses
#         [details]

#         2. Medicinal Properties
#         [details]

#         3. Contribution to Medical Research
#         [details]

#         4. Age Limit of the Plant
#         [details]
#         """
#         response = call_gemini_with_retry([combined_prompt, img_pil])

#         if response:
#             response_text = response.text.strip()
#             name_match = re.search(r"Plant Name:\s*(.+)", response_text)
#             plant_name = name_match.group(1).strip() if name_match else "Unknown"

#             if plant_name != "Unknown":
#                 st.success(f"🌱 Gemini Identified Plant: **{plant_name}**")
#                 culinary = extract_between(response_text, "1.", "2.")
#                 medicinal = extract_between(response_text, "2.", "3.")
#                 research = extract_between(response_text, "3.", "4.")
#                 age_limit = extract_between(response_text, "4.")
#                 display_plant_info(culinary, medicinal, research, age_limit)
#         else:
#             st.error("Could not identify the plant. Please try again later.")

#     # ✅ For model-identified plants, ONE API call for details
#     elif plant_name != "Unknown":
#         prompt = f"""
#         Provide the following details about {plant_name} in EXACTLY this format:
#         1. Culinary Uses
#         2. Medicinal Properties
#         3. Contribution to Medical Research
#         4. Age Limit of the Plant
#         """
#         response = call_gemini_with_retry(prompt)

#         if response:
#             response_text = response.text.strip()
#             culinary = extract_between(response_text, "1.", "2.")
#             medicinal = extract_between(response_text, "2.", "3.")
#             research = extract_between(response_text, "3.", "4.")
#             age_limit = extract_between(response_text, "4.")
#             display_plant_info(culinary, medicinal, research, age_limit)