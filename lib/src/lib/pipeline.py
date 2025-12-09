from lib.config import Arbeitsvereinbarung, segment_config
from lib.improc import (
    convert_pdf_to_image,
    resize_image_aspect_ratio,
    segment_image,
    preprocess_image,
)
import pytesseract
import numpy as np
from typing import List
from datetime import datetime
from lib.celery.queues import process_segment_task
from celery import group
from rich.console import Console
from rich.progress import Progress
from rich.logging import RichHandler
import logging
from dotenv import load_dotenv

load_dotenv()

# Initialize Rich Console and Logger
console = Console()
FORMAT = "%(message)s"
logging.basicConfig(
    level=logging.INFO, format=FORMAT, datefmt="[%X]", handlers=[RichHandler()]
)

logger = logging.getLogger("rich")


def node_process_pdf(pdf_path, resize_height, dpi=300, compress=False):
    """
    Given a pdf path, returns a resized image as a np array.
    """
    image = convert_pdf_to_image(pdf_path, dpi=dpi, compress=compress)

    image = resize_image_aspect_ratio(image, max_width=None, max_height=resize_height)

    image_np = np.array(image)

    return image_np


def node_extract_information_llm(
    segments, model, base_url, api_key, segment_config=segment_config
):
    """
    Function to send each segment to a Celery queue for asynchronous processing.
    """
    # Create a group of tasks
    
    tasks = group(
        process_segment_task.s(
            segment_id,
            segment["array"].tolist(),
            model,
            base_url,
            api_key,
            segment_config,
        )
        for segment_id, segment in segments.items()
    )

    # Execute the group and wait for all tasks to complete
    results = tasks.apply_async()

    # Wait for all tasks to complete and collect results
    task_results = []
    task_results = results.get()  # This waits for all tasks in the group

    # Aggregate results
    extracted_data = {}
    total_tokens = 0

    for task_result in task_results:
        try:
            extracted_data.update(task_result["extracted"])
            total_tokens += task_result["tokens"]
        except KeyError as e:
            logger.error(f"KeyError in task result: {e}")
        except TypeError as e:
            logger.error(f"TypeError in task result: {e}")
        except Exception as e:
            logger.error(f"Unexpected error while aggregating results: {e}")

    num_segs = len(segments)
    avg_tokens = total_tokens / num_segs if num_segs > 0 else 0

    return extracted_data, total_tokens, avg_tokens


def node_extract_digits_tess(ref_array):
    """
    Extracts digits from a reference array using Tesseract OCR.

    Args:
        ref_array: The reference array containing the image data.

    Returns:
        int: The extracted digits as an integer.

    Raises:
        AssertionError: If the extracted string cannot be converted to an integer.
    """
    custom_config = r"--oem 3 --psm 7 outputbase digits"  # Only recognize digits
    digits = pytesseract.image_to_string(ref_array, config=custom_config)
    assert int(digits), "Extracted value is not a valid integer"
    return int(digits)

# TODO use dspy.asyncify
# OR
# one celery group per segment_id -> collect segments for all pds first, then send all segments for a type to a worker
def pipeline(
    pdf_paths: List[str],
    llm_model,
    llm_base_url,
    api_key,
    preprocess=False,
    enhance=False,
    resize_height=1504,
) -> List[Arbeitsvereinbarung]:
    start_time = datetime.now()
    logger.info(
        f"[bold green]Starting pipeline at {start_time}[/]", extra={"markup": True}
    )
    logger.info(f"[bold green]To process {len(pdf_paths)}[/]", extra={"markup": True})
    processed = []
    tokens_used = 0
    avg_tokens_segments = []

    with Progress(console=console) as progress:
        task = progress.add_task("[cyan]Processing PDFs...", total=len(pdf_paths))

        for pdf_path in pdf_paths:
            image_np = node_process_pdf(pdf_path, resize_height=resize_height)
            segments = segment_image(image_np)
            easy = segments["referenznummer"]["array"]
            referenznummer = node_extract_digits_tess(easy)

            segments.pop("referenznummer", None)

            if preprocess:
                for k, v in segments.items():
                    segments[k]["array"] = preprocess_image(v["array"])
            
            if enhance:
                for k, v in segments.items():
                    segments[k]["array"] = preprocess_image(v["array"])

            extracted, tokens_pdf, avg_tokens_segment = node_extract_information_llm(
                segments=segments,
                model=llm_model,
                base_url=llm_base_url,
                api_key=api_key,
            )

            tokens_used += tokens_pdf
            avg_tokens_segments.append(avg_tokens_segment)
            extracted["referenznummer"] = referenznummer
            validated = Arbeitsvereinbarung.model_validate({**extracted}, strict=False)

            processed.append(validated)
            progress.update(task, advance=1)

    end_time = datetime.now()
    elapsed_time = end_time - start_time

    num_pdfs = len(pdf_paths)
    avg_tokens_per_pdf = tokens_used / num_pdfs if num_pdfs > 0 else 0
    avg_tokens_per_segment = np.array(avg_tokens_segments).mean()

    logger.info(
        f"[bold green]Pipeline completed![/] Total tokens used: {tokens_used}. Average Tokens per doc: {avg_tokens_per_pdf}. Average Tokens per segment: {avg_tokens_per_segment}",
        extra={"markup": True},
    )
    logger.info(
        f"[bold green]Total time elapsed: {elapsed_time}[/]", extra={"markup": True}
    )

    return processed, tokens_used, avg_tokens_per_pdf, avg_tokens_per_segment, elapsed_time

