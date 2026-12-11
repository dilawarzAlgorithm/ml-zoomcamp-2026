from io import BytesIO          # Wraps raw bytes in RAM so PIL can open them like a file
from urllib import request      # Built-in Python module for downloading files from URLs
import numpy as np
import onnxruntime as ort
from PIL import Image

# The 10 clothing classes in alphabetical order (matching ImageFolder indices 0–9)
classes = [
    "dress", "hat", "longsleeve", "outwear", "pants",
    "shirt", "shoes", "shorts", "skirt", "t-shirt",
]

# Load the ONNX model ONCE at the global level so AWS Lambda reuses it across warm invocations
session = ort.InferenceSession("clothing_model.onnx", providers=["CPUExecutionProvider"])
input_name = session.get_inputs()[0].name      # Graph input node name ("input")
output_name = session.get_outputs()[0].name    # Graph output node name ("output")

# Downloads an image from a web URL and opens it directly in memory
def download_image(url: str) -> Image.Image:
    with request.urlopen(url) as resp:
        return Image.open(BytesIO(resp.read()))

# Replicates PyTorch's test_transforms (Resize -> ToTensor -> Normalize) using Pillow + NumPy
def preprocess(img: Image.Image) -> np.ndarray:
    img = img.convert("RGB").resize((299, 299), Image.Resampling.BILINEAR)  # Ensure 3 RGB channels & resize to 299x299
    x = np.array(img, dtype=np.float32) / 255.0                           # Scale pixels from [0..255] -> [0.0..1.0]
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)              # ImageNet channel means
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)               # ImageNet channel standard deviations
    x = (x - mean) / std                                                  # Standardize pixel values
    # Transpose (H, W, C) -> (C, H, W) and add batch axis -> (1, 3, 299, 299)
    return np.expand_dims(np.transpose(x, (2, 0, 1)), axis=0)

# AWS Lambda entry point: 'event' holds the incoming JSON request, 'context' holds AWS runtime metadata
def lambda_handler(event, context):
    url = event["url"]                                           # Extract the image URL from the input JSON
    img = download_image(url)                                    # Download the image into a PIL Image
    X = preprocess(img)                                          # Convert image to a (1, 3, 299, 299) float32 NumPy array
    logits = session.run([output_name], {input_name: X})[0][0]   # Run ONNX inference and extract the 10 class logits
    return dict(zip(classes, logits.tolist()))                   # Return class-to-score dict (auto-serialized to JSON by Lambda)