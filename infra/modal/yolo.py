from lib.config import YOLO_MODEL_NAME, MODAL_YOLO_APP_NAME, MODAL_YOLO_FUNCTION_NAME
from lib.yolov8digits import ObjectDetector
import modal
from dotenv import load_dotenv
import os
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
import numpy as np
from PIL import Image
import io
import base64

load_dotenv()

API_KEY = os.getenv("API_KEY")

auth_scheme = HTTPBearer()

MODEL_PATH = "/root/model.onnx"

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install(  # install system libraries for graphics handling
        ["libgl1-mesa-glx", "libglib2.0-0"]
    )
    .pip_install_from_requirements("requirements.txt")
    .pip_install(  # install python libraries for computer vision
        ["fastapi[standard]"]
    )
    .add_local_python_source("lib")
    .add_local_file(local_path="models/yolo.onnx", remote_path=MODEL_PATH)
)


app = modal.App(MODAL_YOLO_APP_NAME, image=image)

MINUTES = 60

iou_threshold = 0.7
score_threshold = 0.25


@app.cls(
    gpu="L4:1",
    timeout=20 * MINUTES,
    secrets=[modal.Secret.from_dotenv(__file__)],
    image=image,
    scaledown_window=20 * MINUTES,
)
@modal.concurrent(max_inputs=100)
class Model:
    @modal.enter()
    def load_model(self):
        # from ultralytics import YOLO

        # self.model = YOLO(YOLO_MODEL_NAME)
        self.object_detector = ObjectDetector(MODEL_PATH)

    @modal.fastapi_endpoint(method="POST", docs=True, label=MODAL_YOLO_FUNCTION_NAME)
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
                image_arr = np.asarray(image_data)[..., :3]

            elif isinstance(image_data, str):
                # Decode base64 string to bytes
                image_bytes = base64.b64decode(image_data)
                # Convert bytes to PIL Image
                input_image = Image.open(io.BytesIO(image_bytes))
                image_arr = np.asarray(input_image)[..., :3]
            else:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="Image data must be a numpy array (as list) or base64 string",
                )

            # Process the image with the model

            # result = self.model.predict(
            #     input_image,
            #     half=True,  # use fp16
            #     save=False,
            #     exist_ok=True,
            #     project=f"{volume_path}/predictions/{model_id}",
            # )
            results = self.object_detector(
                image_arr,
                iou_threshold=iou_threshold,
                score_threshold=score_threshold,
            )

            # Return the array as a list
            return {"success": True, "result": results.to_dict()}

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
