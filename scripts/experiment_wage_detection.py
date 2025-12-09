import polars as pl
from lib.dspy_factory import make_extractor
import numpy as np
import dspy
from dotenv import load_dotenv
import os
from PIL import Image
from tqdm import tqdm
import concurrent.futures

load_dotenv()


folder = "data/Testdaten_Lohn"
folder_lst = os.listdir(folder)
data = []
for im in folder_lst:
    image = Image.open(os.path.join(folder, im))
    data.append({"size": image.size, "id": im.replace("png", "")})
df_files = pl.from_dicts(data, schema_overrides={"id": pl.Int128})

print("number of images: ", len(df_files))

available = df_files["id"].to_list()


df = pl.read_excel(
    "data/gs_25_Testdaten_Lohn_Diakonie.xlsx",
    schema_overrides={
        "Diakonie": pl.Float32,
        "lohn_valueString": pl.String,
        "Referenznummer_1_valueString": pl.Int64,
    },
).rename({"Referenznummer_1_valueString": "id"})
print("number of rows: ", len(df))

df = df.filter(pl.col("id").is_in(available))


df = df.sample(shuffle=True, fraction=0.2, seed=42)
sample_size = len(df)
print(f"sample_size: {sample_size}")

df = df.with_columns(
    pl.col("lohn_valueString")
    .str.replace(" ", ".")
    .str.replace(",", ".")
    .str.replace(",-", "")
    .str.replace("-", "")
    .cast(pl.Float32, strict=False)
    .fill_nan(0.0)
    .fill_null(0.0)
    .alias("azure")
)

df_test = df.with_columns((pl.col("azure") == pl.col("Diakonie")).alias("match"))

azure_accuracy = df_test["match"].mean()

print("accuracy of azure is:", azure_accuracy)

seg_id = "gesamtlohn_euro"

few_shot = True
segment_extractor_method = True

extractor = make_extractor(seg_id, few_shot=few_shot, wages_exp=True)

base_path = "data/Testdaten_Lohn"
results = []


model = "openai/gpt-4.1-mini"
base_url = "https://openrouter.ai/api/v1"

lm = dspy.LM(
    model=f"openai/{model}",
    model_type="chat",
    temperature=0.3,
    api_key=os.getenv("OR_KEY"),
    base_url=base_url,
    cache=False,
)


def process_image(i):
    with dspy.context(lm=lm):
        image_path = os.path.join(base_path, f"{i}.png")
        image = Image.open(image_path)
        image = dspy.Image.from_PIL(image)
        result = extractor(segment=image)
    return result[seg_id]


ids = df["id"].to_list()
with concurrent.futures.ThreadPoolExecutor(max_workers=6) as executor:
    results = list(
        tqdm(executor.map(process_image, ids), total=len(ids), desc="Processing images")
    )

r = pl.Series("llm", results)

df = df.insert_column(-1, r).with_columns(pl.col("llm").cast(pl.Float32, strict=False)
      .fill_nan(0.0)
      .fill_null(0.0)
      .alias("llm"))

df_test = df.with_columns((pl.col("llm") == pl.col("Diakonie")).alias("match"))

llm_accuracy = df_test["match"].mean()

print("accuracy of llm is:", llm_accuracy)


txt_path = f"experiment_results/wages/{model.replace("/","_")}-few-shot-{few_shot}.txt"
with open(txt_path, "w") as f:
    f.write(f"model:        {model}\n")
    f.write(f"few_shot:     {few_shot}\n")
    f.write(f"azure_acc:    {azure_accuracy:.4f}\n")
    f.write(f"llm_accuracy:  {llm_accuracy:.4f}\n")
    f.write(f"sample_size: {sample_size:.4f}\n")
print(f"✅ Plain-text summary written to {txt_path}")
