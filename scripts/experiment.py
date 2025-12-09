import os
import datetime
from dotenv import load_dotenv
import polars as pl
from lib.pipeline import pipeline
from lib.config import MISTRAL_SMALL_MODEL_NAME, MODAL_MISTRAL_SMALL_URL, few_shot_ids
from lib.experiment_helpers import calculate_accuracy, to_dict
from rich.console import Console
from rich.table import Table


def run_experiment(
    description="Azure vs Manual Segmentation pipeline with the reference number extracted with tesseract and the rest with mistral small - after preprocessing -",
):
    load_dotenv()
    api_key = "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"
    console = Console()

    current_time = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    console.print(f"[bold green]Starting experiment at {current_time}[/]")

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
    filtered_ids = [os.path.basename(f).split(".")[0] for f in pdf_files_filtered]

    def load_data_from_csv(file_path, filtered_ids):
        df = pl.read_csv(
            file_path,
            schema_overrides={
                "arbeitgeber_plz": pl.Utf8,
                "schüler_telefon": pl.Utf8,
                "arbeitet_bis": pl.Utf8,
                "arbeitet_von": pl.Utf8,
                "abweichendes_datum": pl.Utf8,
            },
        )

        output_dict = {}
        for row in df.iter_rows(named=True):
            ref_num = row["referenznummer"]
            if ref_num:
                output_dict[ref_num] = {k: v for k, v in row.items()}

        return {
            ref_num: data
            for ref_num, data in output_dict.items()
            if str(ref_num) in filtered_ids
        }

    gt_filtered = load_data_from_csv("data/ground_truth_processed.csv", filtered_ids)
    azure_output_filtered = load_data_from_csv(
        "data/azure_output_processed.csv", filtered_ids
    )

    console.print("\n\nStarting Azure evaluation..,\n\n")
    (
        azure_field_accuracy_tbl,
        azure_file_accuracy_tbl,
        overall_accuracy_azure,
        processed_files,
    ) = calculate_accuracy(azure_output_filtered, gt_filtered)

    console.print("\n\nStarting MMLLM evaluation..,\n\n")

    pipeline_args = {
        "pdf_paths": pdf_files_filtered,
        "llm_model": "mistralai/pixtral-large-2411",
        "llm_base_url": "https://openrouter.ai/api/v1",
        "preprocess": False,
        "resize_height":1504
    }

    results, tokens_used, avg_tokens_per_pdf, avg_tokens_per_segment, elapsed_time = pipeline(api_key=api_key,
        **pipeline_args
    )
    results_dict = to_dict([r.model_dump() for r in results], pdf_files_filtered)
    (
        llm_field_accuracy_tbl,
        llm_file_accuracy_tbl,
        overall_accuracy_llm,
        processed_files,
    ) = calculate_accuracy(results_dict, gt_filtered)

    table = Table(title="Experiment Results")
    table.add_column("Metric", justify="right", style="green")
    table.add_column("Value", justify="right", style="cyan")
    table.add_row("Azure Accuracy", f"{overall_accuracy_azure}")
    table.add_row("MMLLM Accuracy", f"{overall_accuracy_llm}")
    table.add_row("Total Tokens Used", f"{tokens_used}")
    table.add_row("Avg Tokens per PDF", f"{avg_tokens_per_pdf:.2f}")
    table.add_row("Avg Tokens per Segment", f"{avg_tokens_per_segment:.2f}")
    console.print(table)

    current_date = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    results_dir = "experiment_results"
    os.makedirs(results_dir, exist_ok=True)

    filename = f"{results_dir}/experiment_{current_date}.txt"

    with open(filename, "w") as f:
        f.write(f"Experiment Date: {current_date}\n")
        f.write(f"Description: {description}\n\n")

        f.write("Pipeline Arguments:\n")
        f.write("-" * 60 + "\n")
        for arg, value in pipeline_args.items():
            if arg == "pdf_paths":
                f.write(f"{arg}: {len(value)} PDF files\n")
            else:
                f.write(f"{arg}: {value}\n")
        f.write("\n")

        f.write(f"Files processed: {len(processed_files)}\n")
        f.write(f"Azure Accuracy: {overall_accuracy_azure}\n")
        f.write(f"MMLLM Accuracy: {overall_accuracy_llm}\n")
        f.write(f"Token Usage:\n")
        f.write(f"Total Tokens Used: {tokens_used}\n")
        f.write(f"Average Tokens per PDF: {avg_tokens_per_pdf:.2f}\n")
        f.write(f"Average Tokens per Segment: {avg_tokens_per_segment:.2f}\n\n")
        f.write(f"MMLMM time elapsed: {elapsed_time}\n\n")

        f.write("Azure Field Accuracy Table:\n")
        f.write("-" * 60 + "\n")
        for row in azure_field_accuracy_tbl.iter_rows(named=True):
            field = row["field"]
            accuracy = row["accuracy"]
            f.write(f"{field:<30} {accuracy:.4f}\n")
        f.write("\n")

        f.write("LLM Field Accuracy Table:\n")
        f.write("-" * 60 + "\n")
        field_dict = llm_field_accuracy_tbl.select(["field", "accuracy"]).to_dicts()
        for row in field_dict:
            field = row["field"]
            accuracy = row["accuracy"]
            f.write(f"{field:<30} {accuracy:.4f}\n")
        f.write("\n")

        f.write("Azure File Accuracy Table:\n")
        f.write("-" * 60 + "\n")
        azure_file_dict = azure_file_accuracy_tbl.select(
            ["filename", "accuracy"]
        ).to_dicts()
        for row in azure_file_dict:
            file_id = row["filename"]
            accuracy = row["accuracy"]
            f.write(f"{file_id:<15} {accuracy:.4f}\n")
        f.write("\n")

        f.write("LLM File Accuracy Table:\n")
        f.write("-" * 60 + "\n")
        llm_file_dict = llm_file_accuracy_tbl.select(
            ["filename", "accuracy"]
        ).to_dicts()
        for row in llm_file_dict:
            file_id = row["filename"]
            accuracy = row["accuracy"]
            f.write(f"{file_id:<15} {accuracy:.4f}\n")

    console.print(f"Results saved to [bold green]{filename}[/]")


if __name__ == "__main__":
    run_experiment(description="Testing Mistral Small model on form extraction")
