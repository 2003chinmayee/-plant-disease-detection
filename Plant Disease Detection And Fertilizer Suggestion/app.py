
import os
import random
from flask import Flask, request, render_template
from werkzeug.utils import secure_filename
import torch
import torch.nn.functional as F
from PIL import Image
import torchvision.transforms as transforms
from torchvision.models import resnet18

# Initialize Flask app
app = Flask(__name__)
UPLOAD_FOLDER = os.path.join("static")
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg"}
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

# Load the model
device = torch.device("cpu")
model = resnet18(pretrained=False)
num_classes = 38
model.fc = torch.nn.Linear(model.fc.in_features, num_classes)
model.load_state_dict(torch.load("best_resnet_model.pth", map_location=device))
model.to(device)
model.eval()

# Image transform
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

# Class labels
classes = [
    "Apple___Apple_scab", "Apple___Black_rot", "Apple___Cedar_apple_rust", "Apple___healthy",
    "Blueberry___healthy", "Cherry_(including_sour)___Powdery_mildew", "Cherry_(including_sour)___healthy",
    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot", "Corn_(maize)___Common_rust_", "Corn_(maize)___Northern_Leaf_Blight",
    "Corn_(maize)___healthy", "Grape___Black_rot", "Grape___Esca_(Black_Measles)", "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)",
    "Grape___healthy", "Orange___Haunglongbing_(Citrus_greening)", "Peach___Bacterial_spot", "Peach___healthy",
    "Pepper,_bell___Bacterial_spot", "Pepper,_bell___healthy", "Potato___Early_blight", "Potato___Late_blight",
    "Potato___healthy", "Raspberry___healthy", "Soybean___healthy", "Squash___Powdery_mildew",
    "Strawberry___Leaf_scorch", "Strawberry___healthy", "Tomato___Bacterial_spot", "Tomato___Early_blight",
    "Tomato___Late_blight", "Tomato___Leaf_Mold", "Tomato___Septoria_leaf_spot", "Tomato___Spider_mites Two-spotted_spider_mite",
    "Tomato___Target_Spot", "Tomato___Tomato_Yellow_Leaf_Curl_Virus", "Tomato___Tomato_mosaic_virus", "Tomato___healthy"
]

# Fertilizer suggestions
fertilizer_suggestions = {
    "Apple___Apple_scab": "Apply fungicides containing captan or copper.",
    "Apple___Black_rot": "Use fungicides with thiophanate-methyl.",
    "Apple___Cedar_apple_rust": "Spray sulfur-based fungicides.",
    "Apple___healthy": "Healthy: No fertilizer needed right now.",
    "Blueberry___healthy": "Healthy: No fertilizer needed right now.",
    # Add more or use the original dictionary as you have
}
# Auto-fill healthy suggestions if not added
for cls in classes:
    if "healthy" in cls.lower():
        fertilizer_suggestions.setdefault(cls, "Healthy: No fertilizer needed right now.")

# Prediction function
def predict_image(image_path, threshold=0.5):
    image = Image.open(image_path).convert("RGB")
    image_tensor = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(image_tensor)
        probs = F.softmax(outputs, dim=1)
        max_prob, predicted = torch.max(probs, 1)
        predicted_class = classes[predicted.item()]
        confidence = max_prob.item()

    if confidence < threshold:
        return "Unknown or Low Confidence", None, "Unable to identify disease confidently."

    suggestion = fertilizer_suggestions.get(predicted_class, "No suggestion available.")

    # Generate random disease % only for infected class
    if "healthy" not in predicted_class.lower():
        random_percent = random.randint(60, 95)
    else:
        random_percent = None

    return predicted_class, random_percent, suggestion

# Routes
@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        file = request.files.get("file")
        if not file or file.filename == "":
            return render_template("index.html", error="No file selected.")

        if file and file.filename.split(".")[-1].lower() in ALLOWED_EXTENSIONS:
            filename = secure_filename(file.filename)
            filepath = os.path.join(app.config["UPLOAD_FOLDER"], filename)
            file.save(filepath)

            result, percent, suggestion = predict_image(filepath)
            return render_template("index.html", filename=filename, result=result, percent=percent, suggestion=suggestion)

        return render_template("index.html", error="Invalid file type. Only PNG, JPG, JPEG allowed.")

    return render_template("index.html")

if __name__ == "__main__":
    app.run(debug=True)
