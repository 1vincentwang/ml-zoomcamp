import io
import urllib.request

import numpy as np
import onnxruntime as ort
from PIL import Image


MODEL_PATH = "hair_classifier_empty.onnx"

session = ort.InferenceSession(
    MODEL_PATH,
    providers=["CPUExecutionProvider"]
)

input_name = session.get_inputs()[0].name
output_name = session.get_outputs()[0].name


def download_image(url: str) -> Image.Image:
    with urllib.request.urlopen(url) as response:
        image_data = response.read()

    return Image.open(io.BytesIO(image_data)).convert("RGB")


def prepare_image(image: Image.Image) -> np.ndarray:
    image = image.resize((200, 200))

    x = np.array(image, dtype=np.float32)

    # Rescale pixel values from 0–255 to 0–1
    x = x / 255.0

    # Convert HWC → CHW
    x = x.transpose(2, 0, 1)

    # Add batch dimension: CHW → NCHW
    x = np.expand_dims(x, axis=0)

    return x


def predict(url: str) -> float:
    image = download_image(url)
    x = prepare_image(image)

    prediction = session.run(
        [output_name],
        {input_name: x}
    )

    return float(prediction[0].squeeze())


def lambda_handler(event, context):
    url = event["url"]
    result = predict(url)

    return {
        "prediction": result
    }