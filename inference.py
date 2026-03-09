import torch
import numpy as np
from src.model import OCRModel
from src.preprocess import preprocess_image

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = OCRModel()
model.load_state_dict(torch.load("models/ocr_model.pth", map_location=device))
model.to(device)
model.eval()


def predict(image):

    img = preprocess_image(image)

    img = torch.tensor(img).unsqueeze(0).to(device)

    with torch.no_grad():
        output = model(img)

    prediction = torch.argmax(output, dim=-1)

    return prediction