# Source of all code in this file: https://github.com/thawro/yolov8-digits-detection

import numpy as np
from abc import abstractmethod
from pathlib import Path
import onnxruntime as ort
import cv2

def non_maximum_supression(
    boxes_xyxy: np.ndarray, conf: np.ndarray, iou_threshold: float
):
    """Apply Non Maximum Supression and return indices of boxes to keep"""
    # Sort by score
    sorted_indices = np.argsort(conf)[::-1]

    keep_boxes_idxs = []
    while sorted_indices.size > 0:
        # Pick the last box
        box_id = sorted_indices[0].item()
        keep_boxes_idxs.append(box_id)

        # Compute IoU of the picked box with the rest
        ious = calculate_iou(boxes_xyxy[box_id, :], boxes_xyxy[sorted_indices[1:], :])

        # Remove boxes with IoU over the threshold
        keep_indices = np.where(ious <= iou_threshold)[0]

        # print(keep_indices.shape, sorted_indices.shape)
        sorted_indices = sorted_indices[keep_indices + 1]

    return keep_boxes_idxs


def calculate_iou(box_xyxy: np.ndarray, boxes_xyxy: np.ndarray):
    """Return Intersection over Union (IoU) between box and other boxes"""
    # Compute xmin, ymin, xmax, ymax for both boxes
    xmin = np.maximum(box_xyxy[0], boxes_xyxy[:, 0])
    ymin = np.maximum(box_xyxy[1], boxes_xyxy[:, 1])
    xmax = np.minimum(box_xyxy[2], boxes_xyxy[:, 2])
    ymax = np.minimum(box_xyxy[3], boxes_xyxy[:, 3])

    intersection_area = np.maximum(0, xmax - xmin) * np.maximum(0, ymax - ymin)

    box_area = (box_xyxy[2] - box_xyxy[0]) * (box_xyxy[3] - box_xyxy[1])
    boxes_area = (boxes_xyxy[:, 2] - boxes_xyxy[:, 0]) * (
        boxes_xyxy[:, 3] - boxes_xyxy[:, 1]
    )
    union_area = box_area + boxes_area - intersection_area
    return intersection_area / union_area


def xywh2xyxy(boxes_xywh: np.ndarray):
    """Parse boxes format from xywh to xyxy"""
    x, y, w, h = boxes_xywh.T
    x1 = x - w / 2
    y1 = y - h / 2
    x2 = x + w / 2
    y2 = y + h / 2
    boxes_xyxy = np.column_stack((x1, y1, x2, y2))
    return boxes_xyxy.astype(boxes_xywh.dtype)


def xywhn2xywh(boxes_xywhn: np.ndarray, h: int, w: int):
    """Parse boxes format from xywhn to xywh using image height (`h`) and width (`w`)"""
    xn, yn, wn, hn = boxes_xywhn.T
    x = xn * w
    y = yn * h
    w = wn * w
    h = hn * h
    boxes_xywh = np.column_stack((x, y, w, h))
    return boxes_xywh.astype(np.int16)


def resize_pad(
    image: np.ndarray, h: int = 640, w: int = 640, fill_value: int = 114
) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """Resize and Pad an image to reach desired output size (`h x w`).

    Args:
        image (np.ndarray): Image to process.
        h (int, optional): Desired height. Defaults to 640.
        w (int, optional): Desired width. Defaults to 640.
        fill_value (int, optional): Scalar value used for padding. Defaults to 114.

    Returns:
        tuple[np.ndarray, tuple[int, int, int, int]]: (image, padding_tlbr) tuple with
            processed image and padding values.
            Padding values order: [top, left, bottom, right]
    """
    img_h, img_w, img_c = image.shape
    aspect_ratio = img_w / img_h
    if aspect_ratio > 1:
        new_img_w = w
        new_img_h = int(w / aspect_ratio)
    else:
        new_img_h = h
        new_img_w = int(h * aspect_ratio)
    resized_img = cv2.resize(image, (new_img_w, new_img_h))
    padded_img = np.ones((h, w, img_c)) * fill_value
    pad_x = w - new_img_w
    pad_y = h - new_img_h

    pad_top = pad_y // 2
    pad_left = pad_x // 2
    pad_bottom = pad_y - pad_top
    pad_right = pad_x - pad_left
    padded_img[pad_bottom : pad_bottom + new_img_h, pad_left : pad_left + new_img_w] = (
        resized_img
    )
    return padded_img, (pad_top, pad_left, pad_bottom, pad_right)


class Boxes:
    def __init__(self, xywhn, cls, conf, h, w):
        self.xywhn = xywhn
        self.h = h
        self.w = w
        self.cls = cls
        self.conf = conf

    @property
    def xyxyn(self):
        return xywh2xyxy(self.xywhn)

    @property
    def xywh(self):
        bbox_multiplier = np.array([self.w, self.h, self.w, self.h])
        return np.multiply(self.xywhn, bbox_multiplier)

    @property
    def xyxy(self):
        return xywh2xyxy(self.xywh)


class DetectionResults:
    def __init__(
        self,
        orig_image: np.ndarray,
        xywhn: np.ndarray | None = None,
        cls: np.ndarray | None = None,
        conf: np.ndarray | None = None,
    ):
        self.orig_image = orig_image
        h, w = orig_image.shape[:2]
        self.boxes = Boxes(xywhn, cls, conf, h, w)

    @property
    def is_empty(self):
        return self.boxes.cls is None

    @property
    def class_ids(self):
        return self.boxes.cls

    @property
    def conf(self):
        return self.boxes.conf

    def to_dict(self):
        """Convert the detection results to a JSON-serializable dictionary"""
        result = {
            "is_empty": self.is_empty,
        }

        # Only include these if not empty
        if not self.is_empty:
            # Convert NumPy arrays to lists
            result["class_ids"] = self.class_ids.tolist() if self.class_ids is not None else None
            result["confidence"] = self.conf.tolist() if self.conf is not None else None

            # Add box coordinates if needed
            if hasattr(self.boxes, "xyxy"):
                result["boxes"] = self.boxes.xyxy.tolist() if self.boxes.xyxy is not None else None

        # Don't include the image data in the JSON response
        # If needed, you could convert it to base64 or save it separately

        return result



class BasePreprocessing:
    @abstractmethod
    def __call__(
        self, image: np.ndarray, input_h: int, input_w: int, fill_value: int
    ) -> dict[str, np.ndarray]:
        raise NotImplementedError()


class BaseYolo:
    """Object detection model
    The __call__ method must accept `image` and return dict with keys:
    `output0` - output of YOLO model (tensor of shape [1, 4+num_classes, num_boxes])
    """

    @property
    @abstractmethod
    def input_h(self):
        raise NotImplementedError()

    @property
    @abstractmethod
    def input_w(self):
        raise NotImplementedError()

    @abstractmethod
    def __call__(self, image: np.ndarray) -> dict[str, np.ndarray]:
        raise NotImplementedError()


class BaseNonMaxSupression:
    @abstractmethod
    def __call__(
        self,
        output0: np.ndarray,
        max_output_boxes_per_class: int,
        iou_threshold: float,
        score_threshold: float,
    ) -> dict[str, np.ndarray]:
        raise NotImplementedError()


class BasePostprocessing:
    @abstractmethod
    def __call__(
        self,
        input_h: int,
        input_w: int,
        boxes_xywh: np.ndarray,
        padding_tlbr: np.ndarray,
    ) -> dict[str, np.ndarray]:
        raise NotImplementedError()


class BaseObjectDetector:
    def __init__(
        self,
        preprocessing: BasePreprocessing,
        yolo: BaseYolo,
        nms: BaseNonMaxSupression,
        postprocessing: BasePostprocessing,
    ):
        self.preprocessing = preprocessing
        self.yolo = yolo
        self.nms = nms
        self.postprocessing = postprocessing

    def __call__(
        self,
        image: np.ndarray,
        iou_threshold: float = 0.7,
        score_threshold: float = 0.25,
    ):
        return self.inference(image, iou_threshold, score_threshold)

    def _preprocess(self, image: np.ndarray, fill_value: int = 114):
        return self.preprocessing(
            image, self.yolo.input_h, self.yolo.input_w, fill_value
        )

    def _detect(self, image: np.ndarray):
        return self.yolo(image)

    def _nms(
        self,
        output0: np.ndarray,
        max_output_boxes_per_class: int = 100,
        iou_threshold: float = 0.7,
        score_threshold: float = 0.25,
    ):
        return self.nms(
            output0, max_output_boxes_per_class, iou_threshold, score_threshold
        )

    def _postprocess(self, boxes_xywh: np.ndarray, padding_tlbr: np.ndarray):
        return self.postprocessing(
            self.yolo.input_h, self.yolo.input_w, boxes_xywh, padding_tlbr
        )

    def inference(
        self, image: np.ndarray, iou_threshold: float, score_threshold: float
    ):
        preprocessed = self._preprocess(image)
        preprocessed_img, padding_tlbr = (
            preprocessed["preprocessed_img"],
            preprocessed["padding_tlbr"],
        )
        # add batch dim
        preprocessed_img = np.expand_dims(preprocessed_img, 0).astype(np.float32)
        yolo_output = self._detect(preprocessed_img)
        output0 = yolo_output["output0"]
        selected_output = self._nms(
            output0=output0,
            max_output_boxes_per_class=100,
            iou_threshold=iou_threshold,
            score_threshold=score_threshold,
        )
        boxes_xywh, class_scores, class_ids = (
            selected_output["selected_boxes_xywh"],
            selected_output["selected_class_scores"],
            selected_output["selected_class_ids"],
        )
        postprocessed = self._postprocess(boxes_xywh, padding_tlbr)
        boxes_xywhn = postprocessed["boxes_xywhn"]
        if len(class_scores) == 0:
            return DetectionResults(image)
        return DetectionResults(image, boxes_xywhn, class_ids, class_scores)


class Preprocessing(BasePreprocessing):
    def __call__(self, image: np.ndarray, input_h: int, input_w: int, fill_value: int):
        processed_image = image[..., :3]
        processed_image, padding_tlbr = resize_pad(
            processed_image, input_h, input_w, fill_value
        )
        processed_image = processed_image.transpose(2, 0, 1) / 255.0
        return {"preprocessed_img": processed_image, "padding_tlbr": padding_tlbr}


class NonMaxSupression(BaseNonMaxSupression):
    def __call__(
        self, output0, max_output_boxes_per_class, iou_threshold, score_threshold
    ):
        predictions = np.squeeze(output0).T

        # Filter out object confidence scores below threshold
        scores = np.max(predictions[:, 4:], axis=1)
        scores_mask = scores > score_threshold

        predictions = predictions[scores_mask, :]
        scores = scores[scores_mask]

        class_ids = np.argmax(predictions[:, 4:], axis=1)
        boxes_xywh = predictions[:, :4]

        boxes_xyxy = xywh2xyxy(boxes_xywh)

        idxs = non_maximum_supression(boxes_xyxy, scores, iou_threshold)

        return {
            "selected_boxes_xywh": boxes_xywh[idxs],
            "selected_class_scores": scores[idxs],
            "selected_class_ids": class_ids[idxs],
        }


class Postprocessing(BasePostprocessing):
    def __call__(
        self,
        input_h: int,
        input_w: int,
        boxes_xywh: np.ndarray,
        padding_tlbr: np.ndarray,
    ):
        pad_top, pad_left, pad_bottom, pad_right = padding_tlbr
        boxes_xywh -= [pad_left, pad_top, 0, 0]
        pad_y = pad_top + pad_bottom
        pad_x = pad_left + pad_right
        h = input_h - pad_y
        w = input_w - pad_x
        boxes_xywhn = boxes_xywh / [w, h, w, h]
        return {"boxes_xywhn": boxes_xywhn}


class OnnxModel:
    """Base class for ONNX models loading"""

    def __init__(
        self,
        path: str | Path,
        providers: list[str] = ["CUDAExecutionProvider", "CPUExecutionProvider"],
    ):
        path = path if isinstance(path, str) else str(path)
        self.session = ort.InferenceSession(path, providers=providers)
        model_inputs = self.session.get_inputs()
        model_outputs = self.session.get_outputs()
        self.inputs = [
            {"name": input.name, "shape": input.shape} for input in model_inputs
        ]
        self.outputs = [
            {"name": output.name, "shape": output.shape} for output in model_outputs
        ]

    def __call__(self, inputs: dict):
        output_names = [output["name"] for output in self.outputs]
        outputs = self.session.run(output_names, inputs)
        return {name: output for name, output in zip(output_names, outputs)}


class OnnxYolo(OnnxModel):
    """Object detection ONNX model
    The __call__ method must accept `image` and return dict with keys:
    `output0` - output of YOLO model (tensor of shape [1, 4+num_classes, num_boxes])
    """

    def __init__(
        self,
        path: str | Path,
        providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
    ):
        super().__init__(path, providers)
        image_input = self.inputs[0]
        self.input_name = image_input["name"]
        _, self.input_c, self.input_h, self.input_w = image_input["shape"]

    def __call__(self, image):
        inputs = {"images": image}
        return super().__call__(inputs)


class ObjectDetector(BaseObjectDetector):
    def __init__(self, yolo_path: str):
        super().__init__(
            preprocessing=Preprocessing(),
            yolo=OnnxYolo(yolo_path),
            nms=NonMaxSupression(),
            postprocessing=Postprocessing(),
        )
