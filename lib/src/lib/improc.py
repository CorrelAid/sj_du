import cv2
from pdf2image import convert_from_path
import base64
from PIL import Image
import io
from matplotlib import pyplot as plt
import numpy as np
from lib.config import segment_config

def convert_pdf_to_image(pdf_path, dpi=300, compress=False):
    images = convert_from_path(pdf_path, dpi=dpi, first_page=1, last_page=1)

    if images:
        image = images[0]

        # Compress the image
        if compress:
            img_byte_arr = io.BytesIO()
            image.save(img_byte_arr, format="JPEG", quality=80)
            img_byte_arr.seek(0)
            compressed_image = Image.open(img_byte_arr)
            return compressed_image
        else:
            return image
    
    else:
        raise ValueError(f"PDF transformation failed for {pdf_path}. No images returned")

def resize_image_aspect_ratio(image, max_width=None, max_height=None, debug=False):
    """
    Resizes an image while maintaining its aspect ratio.

    Parameters:
        image (PIL.Image.Image): The input image to resize.
        max_width (int, optional): The maximum width of the resized image.
        max_height (int, optional): The maximum height of the resized image.

    Returns:
        PIL.Image.Image: The resized image with the same aspect ratio.
    """
    
    original_width, original_height = image.size

    assert max_height < original_height

    aspect_ratio = original_width / original_height

    if max_width:
        new_width = max_width
        new_height = int(new_width / aspect_ratio)
    elif max_height:
        new_height = max_height
        new_width = int(new_height * aspect_ratio)
    else:
        raise ValueError("Either max_width or max_height must be specified.")
    if debug is True:
        print(f"Converting from {original_width}x{original_height} to {new_width}x{new_height}")
    return image.resize((new_width, new_height), Image.LANCZOS)


def get_uppermost_line_y(image):
    """
    Detects the y-coordinate of the uppermost horizontal line in the given image.

    Parameters:
        image (numpy.ndarray): Input image.

    Returns:
        int: The y-coordinate of the uppermost horizontal line (relative to the original image).

    Raises:
        ValueError: If no horizontal lines are detected.
    """
    height, width = image.shape[:2]

    # Define the boundary (3% less on all sides to account for paper ends forming lines)
    margin = int(0.01 * min(height, width))
    roi = image[margin:height-margin, margin:width-margin]

    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)

    edges = cv2.Canny(gray, 50, 150, apertureSize=3)

    # Detect lines using Hough Line Transform
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=100, minLineLength=100, maxLineGap=10)

    if lines is not None:
        uppermost_line_y = float('inf')

        for line in lines:
            x1, y1, x2, y2 = line[0]
            # Check if the line is horizontal (y-coordinates are approximately the same)
            if abs(y1 - y2) < 10:  # Tolerance for horizontal lines
                if y1 < uppermost_line_y:
                    uppermost_line_y = y1

        # Return the y-coordinate of the uppermost horizontal line (relative to the original image)
        if uppermost_line_y != float('inf'):
            return int(uppermost_line_y + margin)

    # Raise an exception if no lines are detected
    raise ValueError("No horizontal lines detected in the image.")

def segment_image(image,segment_config=segment_config):
    """
    Given an image as np array and a segment config, returns segments as a a dictionary with the segment config id as key and the vale being a sub dict with an np array and coordinates.     
    """
    uppermost_y = get_uppermost_line_y(image)

    image_height, image_width = image.shape[:2]
    adj_height = image_height - uppermost_y
    extracted_segments = {}

    for config in segment_config:
        # Calculate the box coordinates in pixels, adjusted relative to the uppermost line
        x = int(config["x_percent"] / 100 * image_width)
        y = int((config["y_percent"] / 100 * adj_height) + uppermost_y)

        width = int(config["width_percent"] / 100 * image_width)
        height = int(config["height_percent"] / 100 * adj_height)

        segment = image[y : y + height, x : x + width]

        extracted_segments[config["id"]] = {"array": segment, "coordinates": (x, y, width, height)}

    return extracted_segments

def preprocess_image(
    image,
    bilateral_d=8,
    adaptive_thresh_block_size=11,
    adaptive_thresh_C=2.5,
    morph_kernel_size=(3, 3),
    erosion_iterations=2,
    debug=False,
):
    # Convert image to numpy array and apply bilateral filter for denoising
    denoised = cv2.bilateralFilter(
        image, d=bilateral_d, sigmaColor=75, sigmaSpace=75
    )

    # Convert to grayscale and apply adaptive thresholding
    thresholded = cv2.adaptiveThreshold(
        cv2.cvtColor(denoised, cv2.COLOR_BGR2GRAY),
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        adaptive_thresh_block_size,
        adaptive_thresh_C,
    )

    # Apply erosion using a rectangular kernel
    eroded = cv2.erode(
        thresholded,
        cv2.getStructuringElement(cv2.MORPH_RECT, morph_kernel_size),
        iterations=erosion_iterations,
    )

    # Debug: Show intermediate steps
    if debug:
        images, titles = [np.array(image), eroded], ["Original", "Output"]
        plt.figure(figsize=(50, 20))
        for i, img in enumerate(images):
            plt.subplot(1, len(images), i + 1)
            plt.imshow(img, cmap="gray" if len(img.shape) == 2 else None)
            plt.title(titles[i])
            plt.axis("off")
        plt.tight_layout()
        plt.show()

    return eroded

def encode_image(image_path):
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode("utf-8")