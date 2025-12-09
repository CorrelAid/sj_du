from pytest import fixture
from dotenv import load_dotenv
import os
import polars as pl
from lib.config import few_shot_ids, segment_config
from lib.pipeline import node_process_pdf
from lib.improc import segment_image



load_dotenv()


class Secret:
    def __init__(self, value):
        self.value = value

    def __repr__(self):
        return "Secret(********)"

    def __str___(self):
        return "*******"


@fixture(scope="session")
def api_key():
    return Secret(os.getenv("API_KEY"))


@fixture(scope="session")
def ground_truth():
    df = pl.read_csv("data/ground_truth.csv", dtypes={"arbeitgeber_plz": pl.Utf8})
    ground_truth = {}
    for row in df.iter_rows(named=True):
        ref_num = row["referenznummer"]
        if ref_num:
            ground_truth[ref_num] = {k: v for k, v in row.items()}

    return ground_truth


@fixture()
def pdf_files():
    pdf_files = [
        os.path.join("data/examples/", f)
        for f in os.listdir("data/examples/")
        if f.lower().endswith(".pdf")
    ]
    return pdf_files


@fixture()
def filtered_pdf_files():
    pdf_files = [
        os.path.join("data/examples/", f)
        for f in os.listdir("data/examples/")
        if f.lower().endswith(".pdf")
    ]
    pdf_files_filtered = [
        f
        for f in pdf_files
        if int(os.path.basename(f).split(".")[0]) not in few_shot_ids
    ]
    assert len(pdf_files) != len(pdf_files_filtered)
    return pdf_files_filtered


@fixture()
def filtered_ground_truth(ground_truth, filtered_pdf_files):
    # Extract IDs from filtered PDF files
    filtered_ids = [os.path.basename(f).split(".")[0] for f in filtered_pdf_files]

    filtered_gt = {
        ref_num: data
        for ref_num, data in ground_truth.items()
        if str(ref_num) in filtered_ids
    }
    return filtered_gt

@fixture()
def segmented_560263():
    pdf_path = "data/examples/560263.pdf"
    image_np = node_process_pdf(pdf_path)
    segments = segment_image(image_np)
    return segments
