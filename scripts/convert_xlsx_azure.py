import polars as pl
from lib.config import Arbeitsvereinbarung
import os
import json
from datetime import datetime, time


def get_translation_dict(model):
    translation_dict = {}
    for field_name, field in model.model_fields.items():
        translation = field.json_schema_extra.get("translation")
        translation_dict[translation] = field_name
    return translation_dict


translation_dict = get_translation_dict(Arbeitsvereinbarung)


def convert_selected_to_bool(df: pl.DataFrame) -> pl.DataFrame:
    for col in df.columns:
        if df[col].dtype == pl.Utf8:
            if df.filter(pl.col(col).str.contains(":selected:")).height > 0:
                # Convert strings with ":selected:" to True, and None values to False
                df = df.with_columns(
                    pl.when(pl.col(col).is_null())
                    .then(False)
                    .otherwise(pl.col(col).str.contains(":selected:"))
                    .alias(col)
                )
    return df


def clean_strings(data):
    lst = list(data)
    procs = []
    for value in lst:
        if isinstance(value, str):
            proc = value.replace("\n", "").replace("\r", "").replace("- ", " ")
            procs.append(proc)
        else:
            procs.append(value)
    return procs


def convert_column_types(df: pl.DataFrame, azure=False) -> pl.DataFrame:
    bool_columns = [
        "einwilligung_arbeitgeber_ja",
        "einzahler_entspricht_arbeitgeber",
        "einwilligung_schüler",
    ]

    int_columns = [
        "referenznummer",
        "anzahl_teilnehmer",
    ]

    float_columns = ["gesamtlohn_euro"]

    time_columns = ["arbeitet_von", "arbeitet_bis"]

    for col in bool_columns:
        if col in df.columns:
            df = df.with_columns(pl.col(col).cast(pl.Boolean).alias(col))

    for col in int_columns:
        if col in df.columns:
            df = df.with_columns(pl.col(col).cast(pl.Int64).alias(col))

    for col in float_columns:
        if col in df.columns:
            df = df.with_columns(
                pl.col(col)
                .cast(str)
                .str.replace_all(",-", "")
                .str.replace_all(",", ".")
                .alias(col)
            )

    for col in time_columns:
        if col in df.columns:
            if azure:
                df = df.with_columns(
                    pl.col(col)
                    .str.replace_all(" ", "")
                    .str.replace_all(":", "")
                    .str.zfill(4)
                    .str.strptime(pl.Time, "%H%M", strict=False)
                    .dt.strftime(
                        "%H:%M",
                    )
                )
            else:
                df = df.with_columns(
                    pl.col(col)
                    .cast(pl.Time, strict=False)
                    .dt.strftime(
                        "%H:%M",
                    )
                )

    df = df.with_columns(
        pl.col("schüler_telefon")
        .str.replace_all(r"\.", "")
        .str.replace_all(r"-", "")
        .str.replace_all(r" ", "")
        .str.replace_all(r"/", "")
        .alias("schüler_telefon")
    )

    df = df.with_columns(
        pl.col("arbeitgeber_e_mail")
        .str.replace_all(r" ", "")
        .alias("arbeitgeber_e_mail")
    )
    if azure:
        df = df.with_columns(
            pl.col("abweichendes_datum")
            .str.replace_all(r" ", "")
            .str.replace_all(r"\.", "")
            .str.strptime(pl.Date, "%d%m%Y", strict=False)
            .dt.strftime("%d.%m.%Y")
            .alias("abweichendes_datum")
        )
    else:
        df = df.with_columns(
            pl.col("abweichendes_datum")
            .cast(pl.Date, strict=False)
            .dt.strftime("%d.%m.%Y")
            .alias("abweichendes_datum")
        )

    for col in df.columns:
        if df[col].dtype == pl.Utf8:
            df = df.with_columns(
                pl.col(col)
                .map_batches(lambda x: pl.Series(clean_strings(x)))
                .alias(col)
            )

    return df


json_files = [
    os.path.join("data/output_azure", f)
    for f in os.listdir("data/output_azure")
    if f.lower().endswith(".json")
]

json_data_list = []
for file_path in json_files:
    with open(file_path, "r", encoding="utf-8") as file:
        json_data = json.load(file)
        fields = json_data["documents"][0]["fields"]
        processed_fields = {k: v.get("content", None) for k, v in fields.items()}
        json_data_list.append(processed_fields)


df = pl.from_dicts(
    json_data_list,
    schema_overrides={"abweichendes Datum": str, "Startzeit": str, "Endezeit": str},
)

df = df.rename(translation_dict)
df = df[list(translation_dict.values())]
df = convert_selected_to_bool(df)
df = convert_column_types(df, azure=True)
dicts = df.to_dicts()

validated_rows = []
for row_dict in dicts:
    validated_rows.append(Arbeitsvereinbarung.model_validate(row_dict))

df.write_csv("data/azure_output_processed.csv")

df = pl.read_excel("data/ground_truth.xlsx")
df = df.rename(translation_dict)
df = df[list(translation_dict.values())]

df = convert_selected_to_bool(df)
df = convert_column_types(df)

dicts = df.to_dicts()

validated_rows = []
for row_dict in dicts:
    validated_rows.append(Arbeitsvereinbarung.model_validate(row_dict))

df.write_csv("data/ground_truth_processed.csv")
