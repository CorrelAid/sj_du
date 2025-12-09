
import polars as pl
import os

def to_dict(results,pdf_files):
    results_dict = {}
    for i, result in enumerate(results):
        filename = os.path.basename(pdf_files[i])
        results_dict[int(os.path.splitext(filename)[0])] = result
    return results_dict

def calculate_accuracy(results, ground_truth):
    """Calculate accuracy between pipeline results and ground truth data."""
    field_data = []
    processed_files = set()

    for filename, expected in ground_truth.items():
        if not isinstance(filename,int):
            filename = int(filename)

        if filename in results:
            actual = results[filename]
            processed_files.add(filename)
        else:
            raise RuntimeError(f"Warning: Key {filename} not found in dict to compare")

        for field in set(expected.keys()) | set(actual.keys()):
            expected_value = expected.get(field, "")
            actual_value = actual.get(field, "")
            if isinstance(expected_value, str) and isinstance(actual_value, str):
                expected_value = expected_value.lower().strip()
                actual_value = actual_value.lower().strip()
            try:
                assert expected_value == actual_value
                correct = True
            except AssertionError:
                print(
                    "field:",
                    field,
                    "\nexpected:",
                    expected_value, " ", type(expected_value),
                    "\nactual: ",
                    actual_value, "", type(actual_value),
                    "\n\n",
                )
                correct = False
            field_data.append(
                {
                    "field": field,
                    "correct": correct,
                    "filename": filename,
                }
            )

    if not field_data:
        return None, None, 0, processed_files

    df = pl.DataFrame(field_data)

    field_accuracy_tbl = (
        df.group_by("field")
        .agg([pl.col("correct").sum().alias("correct"), pl.count().alias("total")])
        .with_columns((pl.col("correct") / pl.col("total") * 100).alias("accuracy"))
        .sort("field")
    )

    file_accuracy_tbl = (
        df.group_by("filename")
        .agg([pl.col("correct").sum().alias("correct"), pl.count().alias("total")])
        .with_columns((pl.col("correct") / pl.col("total") * 100).alias("accuracy"))
        .sort("filename")
    )

    overall_accuracy = (df["correct"].sum() / len(df) * 100) if len(df) > 0 else 0

    return field_accuracy_tbl, file_accuracy_tbl, overall_accuracy, processed_files