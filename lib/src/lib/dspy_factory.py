import dspy
from typing import get_type_hints
from lib.config import (
    Arbeitsvereinbarung,
    segment_config,
    few_shot_ids,
    few_shot_ids_wage_exp
)
import numpy as np
import polars as pl
from lib.improc import convert_pdf_to_image, segment_image
from PIL import Image

# Get type hints for all fields
type_hints = get_type_hints(Arbeitsvereinbarung)


class RawExtractionText(dspy.Signature):
    """Characterwise OCR: First extract characters from handwritten German form segments and then assemble into specified data fields."""

    segment: dspy.Image = dspy.InputField(
        description="Image segment of handwritten German form to process"
    )


class RawExtractionBoxSingle(dspy.Signature):
    """Analyze a segment of a handwritten German form to determine if a single checkbox is marked (checked)."""

    segment: dspy.Image = dspy.InputField(
        description="An image of the segment containing a single checkbox to evaluate."
    )


class RawExtractionBoxMultiple(dspy.Signature):
    """Analyze a segment of a handwritten German form to determine whether a specific checkbox is marked (checked) among two checkboxes."""

    segment: dspy.Image = dspy.InputField(
        description="An image of the segment containing two checkboxes, including the specific checkbox to evaluate."
    )

class RawExtractionWage(dspy.Signature):
    """Extracts wages from form segments"""
    segment: dspy.Image = dspy.InputField(
        description="Segment of a form with input fields for handwritten digits. The handwritten digits might be placed outside of the dedicated fields or the field might be empty. The amount is formatted with a comma separating euros and cents, where the euro amount is likely to be one or two digits."
    )


def make_extractor(segment_id, few_shot=True, wages_exp=False):
    try:
        if segment_id in ["schüler_einwilligung", "überweiser_entspricht_arbeitgeber"]:
            SegmentOCR = RawExtractionBoxSingle
        elif segment_id == "arbeitgeber_einwilligung":
            SegmentOCR = RawExtractionBoxMultiple
        elif segment_id == "gesamtlohn_euro":
            SegmentOCR = RawExtractionWage
        else:
            SegmentOCR = RawExtractionText

        segment_conf = next((s for s in segment_config if s["id"] == segment_id), None)
        if not segment_conf:
            raise ValueError(f"Segment ID '{segment_id}' not found in segment_config")

        if "subfields" in segment_conf:
            fields_ids = segment_conf["subfields"]
        else:
            fields_ids = [segment_id]

        for field_id in fields_ids:
            if field_id not in type_hints:
                raise ValueError(
                    f"Field ID '{field_id}' not found in Arbeitsvereinbarung type hints"
                )

            field_type = type_hints[field_id]

            if field_id not in Arbeitsvereinbarung.model_fields:
                raise ValueError(
                    f"Field ID '{field_id}' not found in Arbeitsvereinbarung model fields"
                )

            SegmentOCR = SegmentOCR.append(
                name=field_id,
                field=dspy.OutputField(
                    description=Arbeitsvereinbarung.model_fields[field_id].description
                ),
                type_=field_type,
            )

        extractor_raw = dspy.Predict(SegmentOCR)
        if few_shot:

            teleprompter = dspy.LabeledFewShot()

            if wages_exp:
                base_path = "data/Testdaten_Lohn"
            else:
                base_path = "data/examples"
            examples = []

            if wages_exp:
                few_shot_ids = few_shot_ids_wage_exp
                df = pl.read_excel(
                    "data/gs_25_Testdaten_Lohn_Diakonie.xlsx",
                    schema_overrides={
                        "Diakonie": pl.Float32,
                        "lohn_valueString": pl.String,
                        "Referenznummer_1_valueString": pl.Int64,
                    },
                ).rename({"Referenznummer_1_valueString": "referenznummer", "Diakonie": "gesamtlohn_euro"})
                df = df.filter(pl.col("referenznummer").is_in(few_shot_ids))
            else:
                df = pl.read_csv("data/ground_truth_processed.csv")
                df = df.filter(pl.col("referenznummer").is_in(few_shot_ids))
            
            for image_id in few_shot_ids:
                if wages_exp:
                    image_path = f"{base_path}/{image_id}.png"
                    segment = Image.open(image_path)

                else:
                    pdf_path = f"{base_path}/{image_id}.pdf"
                    image = convert_pdf_to_image(pdf_path)
                    image_np = np.array(image)
                    segments = segment_image(image_np)
                    segment = segments[segment_id]
                    segment = Image.fromarray(Image.fromarray(np.array(segment["array"], dtype=np.uint8)))

                row = (
                    df.filter(pl.col("referenznummer") == image_id)
                    .select(fields_ids)
                    .row(0)
                )
                row_dict = {fields_ids[i]: row[i] for i in range(len(fields_ids))}

                segment_img = dspy.Image.from_PIL(
                    segment
                )

                dct = {}
                for k, v in row_dict.items():
                    dct[k] = v

                examples.append(
                    dspy.Example(segment=segment_img, **dct).with_inputs("segment")
                )

            if not examples:
                raise ValueError(f"No valid examples found for segment '{segment_id}'")

            extractor_few_shot = teleprompter.compile(
                student=extractor_raw, trainset=examples
            )
            return extractor_few_shot
        return extractor_raw

    except Exception as e:
        print(f"Error in make_extractor for segment '{segment_id}': {e}")
        raise
