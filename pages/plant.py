import streamlit as st
import torch
import torchvision.transforms as transforms
from PIL import Image
import google.generativeai as genai
import re
import torch.nn as nn
import torchvision.models as models

# Configure Gemini API
genai.configure(api_key="AIzaSyBNUOj44fUor7rpwQfFCaLmEaqktx9Z3lk")
gemini_model = genai.GenerativeModel("gemini-2.5-flash-lite")

# Define the model architecture
class MedicinalPlantClassifier(nn.Module):
    def __init__(self, num_classes=40):
        super(MedicinalPlantClassifier, self).__init__()
        
        # Use EfficientNet as base model
        self.base_model = models.efficientnet_b0(pretrained=False)
        
        # Replace classifier head
        num_ftrs = self.base_model.classifier[1].in_features
        self.base_model.classifier = nn.Sequential(
            nn.Dropout(p=0.3),
            nn.Linear(num_ftrs, 512),
            nn.ReLU(),
            nn.Dropout(p=0.3),
            nn.Linear(512, num_classes)
        )
        
    def forward(self, x):
        return self.base_model(x)

# Load Trained Model
@st.cache_resource
def load_model():
    model_path = r"C:\Users\nisha\Downloads\Botanical classificaation-20250529T044937Z-1-001\Botanical classificaation\best_plant_classifier.pt"
    
    # Get class names (hardcoded since we're loading just the model weights)
    class_names = [
        'Aloevera', 'Amla', 'Amruta_Balli', 'Arali', 'Ashoka', 
        'Ashwagandha', 'Avacado', 'Bamboo', 'Basale', 'Betel', 
        'Betel_Nut', 'Brahmi', 'Castor', 'Curry_Leaf', 'Doddapatre', 
        'Ekka', 'Ganike', 'Gauva', 'Geranium', 'Henna', 
        'Hibiscus', 'Honge', 'Insulin', 'Jasmine', 'Lemon', 
        'Lemon_grass', 'Mango', 'Mint', 'Nagadali', 'Neem', 
        'Nithyapushpa', 'Nooni', 'Pappaya', 'Pepper', 'Pomegranate', 
        'Raktachandini', 'Rose', 'Sapota', 'Tulasi', 'Wood_sorel'
    ]
    
    # Create model
    model = MedicinalPlantClassifier(num_classes=len(class_names))
    
    # Load weights
    model.load_state_dict(torch.load(model_path, map_location=torch.device("cpu")))
    model.eval()  # Set model to evaluation mode
    
    return model, class_names

# Define transformations (must match what was used during training)
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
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

# Main Streamlit app
def main():
    st.title("🌿 Indian Medicinal Plant Identification System")
    st.write("Upload an image of a medicinal plant, and the system will classify it and provide detailed information.")
    
    # Load model and class names
    try:
        model, class_names = load_model()
        st.success(f"Model loaded successfully with {len(class_names)} plant classes")
    except Exception as e:
        st.error(f"Error loading model: {e}")
        st.error("Please check the model path: C:\\Users\\Aman Tiwari\\Downloads\\Botanical classificaation-20250422T082413Z-001\\Botanical classificaation\\best_plant_classifier.pt")
        return
    
    # File uploader
    uploaded_file = st.file_uploader("Upload an image...", type=["jpg", "png", "jpeg"])
    
    if uploaded_file:
        # Display image
        image = Image.open(uploaded_file)
        st.image(image, caption="Uploaded Image", use_column_width=True)
        
        st.info("Analyzing image... please wait.")
        
        # Preprocess image and make prediction
        try:
            # Preprocess Image
            image_tensor = transform(image).unsqueeze(0)  # Add batch dimension
            
            with torch.no_grad():
                outputs = model(image_tensor)
                _, predicted = torch.max(outputs, 1)
                plant_name = class_names[predicted.item()]
                
                # Display result
                st.success(f"🌱 Identified Plant: **{plant_name}**")
                
                # Call Gemini API for plant information
                if plant_name:
                    st.subheader(f"Getting detailed information about {plant_name}...")
                    prompt = f"""
                    Provide the following details about the medicinal plant {plant_name}, keep it in given below format only:
                    1. Culinary Uses
                    2. Medicinal Properties
                    3. Contribution to Medical Research
                    4. Age Limit of the Plant
                    
                    Format your response with headings "1.", "2.", "3.", and "4." followed by the relevant information.
                    """
                    
                    try:
                        response = gemini_model.generate_content(prompt)
                        response_text = response.text
                        
                        culinary = extract_between(response_text, "1.", "2.")
                        medicinal = extract_between(response_text, "2.", "3.")
                        research = extract_between(response_text, "3.", "4.")
                        age_limit = extract_between(response_text, "4.")
                        
                        # Display extracted information
                        display_plant_info(culinary, medicinal, research, age_limit)
                    except Exception as e:
                        st.error(f"Error getting plant information: {e}")
        
        except Exception as e:
            st.error(f"Error processing image: {e}")
            st.error("Please try a different image or check if the model is properly loaded.")

if __name__ == "__main__":
    main()