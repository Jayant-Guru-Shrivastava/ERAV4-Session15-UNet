import gradio as gr
import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
import numpy as np
import os
from model import UNet

# Configuration
# Using the best performing model from experiments
# Adjust these matches your best trained model
DOWNSAMPLE_MODE = 'strided_conv'
UPSAMPLE_MODE = 'upsampling' 
MODEL_PATH = 'model.pth'

# Check if model exists, if not, try to find another one or warn
if not os.path.exists(MODEL_PATH):
    # Fallback to recursively finding a .pth file in results
    found = False
    for root, dirs, files in os.walk('results'):
        for file in files:
            if file.endswith('.pth'):
                MODEL_PATH = os.path.join(root, file)
                # Try to infer config from filename
                # Expected format: DS-{ds}_US-{us}_Loss-{loss}_best.pth
                try:
                    parts = file.split('_')
                    for part in parts:
                        if part.startswith('DS-'):
                            DOWNSAMPLE_MODE = part.replace('DS-', '')
                        if part.startswith('US-'):
                            UPSAMPLE_MODE = part.replace('US-', '')
                except:
                    pass
                found = True
                break
        if found: break
    
    if not found:
        print("Warning: No model file found in results/")

print(f"Loading model from {MODEL_PATH} with DS={DOWNSAMPLE_MODE}, US={UPSAMPLE_MODE}")

# Load Model
device = torch.device('cpu') # HF Spaces usually CPU-only on free tier
model = UNet(n_channels=3, n_classes=1, downsample_mode=DOWNSAMPLE_MODE, upsample_mode=UPSAMPLE_MODE)
if os.path.exists(MODEL_PATH):
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.to(device)
model.eval()

# Transform
transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])

def predict(image):
    if image is None:
        return None
    
    # Preprocess
    img_tensor = transform(image).unsqueeze(0).to(device)
    
    # Inference
    with torch.no_grad():
        output = model(img_tensor)
        prob = torch.sigmoid(output)[0, 0]
        mask = (prob > 0.5).cpu().numpy().astype(np.uint8) * 255
        
    # Resize mask back to original image size
    mask_img = Image.fromarray(mask).resize(image.size, resample=Image.NEAREST)
    
    # Overlay for better visualization
    # Create a red overlay
    overlay = Image.new("RGBA", image.size, (255, 0, 0, 0))
    # Paste red color where mask is white
    # We need a mask that is purely the shape
    
    # Simple return: Image, Mask, Overlay
    return mask_img

# Gradio Interface
iface = gr.Interface(
    fn=predict,
    inputs=gr.Image(type="pil", label="Input Image"),
    outputs=gr.Image(type="pil", label="Predicted Pet Segmentation"),
    title="UNet Pet Segmentation",
    description=f"UNet trained on Oxford-IIIT Pet Dataset.\nConfiguration: {DOWNSAMPLE_MODE} + {UPSAMPLE_MODE}",
    examples=[]
)

if __name__ == "__main__":
    iface.launch()
