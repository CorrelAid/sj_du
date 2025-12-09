import os
from lib.pipeline import pipeline
from lib.helpers import calculate_accuracy


def to_dict(results,pdf_files):
    results_dict = {}
    for i, result in enumerate(results):
        filename = os.path.basename(pdf_files[i])
        results_dict[os.path.splitext(filename)[0]] = result
    return results_dict


# def test_accuracy_base(api_key, ground_truth, pdf_files):
#     """Test pipeline accuracy against ground truth data."""
#     # Get PDF files

#     results = pipeline(pdf_files, api_key=api_key.value)

#     results_dict = to_dict(results)

#     _, _, overall_accuracy, processed_files = calculate_accuracy(
#         results_dict, ground_truth
#     )

#     assert overall_accuracy >= 95.0, (
#         f"Overall accuracy for base pipeline {overall_accuracy:.2f}% is below threshold of 95.0%"
#     )



def test_accuracy_few_shot(api_key, filtered_ground_truth, filtered_pdf_files):
    """Test pipeline accuracy against ground truth data."""
    results = pipeline(filtered_pdf_files, api_key=api_key.value, few_shot=True)

    results_dict = to_dict(results,filtered_pdf_files)

    _, _, overall_accuracy, processed_files = calculate_accuracy(
        results_dict, filtered_ground_truth
    )

    assert overall_accuracy >= 95.0, (
        f"Overall accuracy for compressed and few shot pipeline {overall_accuracy:.2f}% is below threshold of 95.0%"
    )
