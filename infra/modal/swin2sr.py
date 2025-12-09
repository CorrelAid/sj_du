import modal
from dotenv import load_dotenv
import os
from lib.config import (
    SWIN_MODEL_NAME,
    MODAL_SWIN_APP_NAME,
    MODAL_SWIN_FUNCTION_NAME,
)
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
import numpy as np
from PIL import Image
import io
import base64

load_dotenv()

API_KEY = os.getenv("API_KEY")

image = (
    modal.Image.debian_slim()
    .pip_install(  # required to build flash-attn
        "huggingface_hub", "fastapi", "python-dotenv", "transformers[torch]", "pillow", "numpy"
    )
    # .run_function(download_model_to_image)
    .add_local_python_source("lib")
)

app = modal.App(MODAL_SWIN_APP_NAME)

N_GPU = 1
PORT = 8000
MINUTES = 60

auth_scheme = HTTPBearer()


@app.cls(
    gpu=f"L40S:{N_GPU}",
    timeout=20 * MINUTES,
    secrets=[modal.Secret.from_dotenv(__file__)],
    image=image,
    scaledown_window=20 * MINUTES,
)
@modal.concurrent(max_inputs=100)
class Model:
    @modal.enter()
    def load_model(self):
        from transformers import pipeline

        self.pipe = pipeline(
            "image-to-image", model=SWIN_MODEL_NAME
        )
        print(f"Model {SWIN_MODEL_NAME} loaded successfully")

    @modal.fastapi_endpoint(method="POST", docs=True, label=MODAL_SWIN_FUNCTION_NAME)
    def generate(
        self, request: dict, token: HTTPAuthorizationCredentials = Depends(auth_scheme)
    ):
        if token.credentials != os.getenv("API_KEY"):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Incorrect bearer token",
                headers={"WWW-Authenticate": "Bearer"},
            )

        try:
            # Extract image data from request - can be numpy array or base64 string
            image_data = request.get("image", None)
            if image_data is None:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="No image data provided",
                )

            # Handle numpy array input
            if isinstance(image_data, list):
                # Convert list to numpy array
                numpy_array = np.array(image_data, dtype=np.uint8)
                # Convert numpy array to PIL Image
                input_image = Image.fromarray(numpy_array)
            # Handle base64 string input
            elif isinstance(image_data, str):
                # Decode base64 string to bytes
                image_bytes = base64.b64decode(image_data)
                # Convert bytes to PIL Image
                input_image = Image.open(io.BytesIO(image_bytes))
            else:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="Image data must be a numpy array (as list) or base64 string",
                )

            # Process the image with the model
            result = self.pipe(input_image)

            # Convert the processed image to a NumPy array
            result_array = np.array(result)

            # Return the array as a list
            return {"success": True, "processed_image": result_array.tolist()}

        except ValueError as ve:
            # Handle specific ValueError (e.g., shape mismatch)
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=f"ValueError: {str(ve)}",
            )

        except Exception as e:
            # Handle any other unexpected errors
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"An unexpected error occurred: {str(e)}",
            )
