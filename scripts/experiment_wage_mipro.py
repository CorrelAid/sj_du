import dspy
from dspy.teleprompt import MIPROv2
import polars as pl
from lib.dspy_factory import make_extractor
import numpy as np
from dotenv import load_dotenv
import os
from PIL import Image
from tqdm import tqdm
import pprint
import json
import concurrent.futures

load_dotenv()

seg_id = "gesamtlohn_euro"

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
).rename({"Referenznummer_1_valueString": "id", "Diakonie": seg_id})
print("number of rows: ", len(df))

df = df.filter(pl.col("id").is_in(available))

df_test = df.sample(shuffle=True, fraction=0.2, seed=42)

df_train = df.filter(~pl.col("id").is_in(df_test["id"].to_list()))


sample_size = len(df_test)
print(f"sample_size: {sample_size}")


base_path = "data/Testdaten_Lohn"

trainset = [
    dspy.Example(
        segment=dspy.Image.from_PIL(
            Image.open(os.path.join(base_path, f"{x['id']}.png"))
        ),
        gesamtlohn_euro=x[seg_id],
    ).with_inputs("segment")
    for x in df_train.iter_rows(named=True)
]

class Program(dspy.Module):
    def __init__(self):
        super().__init__()
        self.prog = make_extractor(seg_id, few_shot=False, wages_exp=True)

    def forward(self, segment):
        return self.prog(segment=segment)


model = "google/gemini-2.5-flash-preview-05-20"
base_url = "https://openrouter.ai/api/v1"

lm = dspy.LM(
    model=f"openai/{model}",
    model_type="chat",
    temperature=0.3,
    api_key=os.getenv("OR_KEY"),
    base_url=base_url,
    cache=False,
)

dspy.settings.configure(lm=lm)


def metric_func(example, prediction, trace=None):
    match = float(prediction[seg_id]) == float(example[seg_id])
    return match


teleprompter_optimizer = MIPROv2(
    metric=metric_func, prompt_model=lm, task_model=lm, num_threads=10, auto="medium", max_labeled_demos=5
)

optimized = teleprompter_optimizer.compile(
    Program(), trainset=trainset, requires_permission_to_run=True
)

print(optimized)

base = "experiment_results/wages/mipro"

optimized.save(
    os.path.join(base, "dspy_program/"),
    save_program=True
)

optimized = dspy.load(os.path.join(base, "dspy_program/"))



def process_image(i):
    with dspy.context(lm=lm):
        image_path = os.path.join(base_path, f"{i}.png")
        image = Image.open(image_path)
        image = dspy.Image.from_PIL(image)
        result = optimized(segment=image)
    return result[seg_id]


ids = df_test["id"].to_list()
with concurrent.futures.ThreadPoolExecutor(max_workers=6) as executor:
    results = list(
        tqdm(executor.map(process_image, ids), total=len(ids), desc="Processing images")
    )

r = pl.Series("llm", results)

df_test = df_test.insert_column(-1, r).with_columns(
    pl.col("llm")
    .cast(pl.Float32, strict=False)
    .fill_nan(0.0)
    .fill_null(0.0)
    .alias("llm")
)

df_test = df_test.with_columns((pl.col("llm") == pl.col(seg_id)).alias("match"))

llm_accuracy = df_test["match"].mean()

print("accuracy of llm is:", llm_accuracy)


txt_path = (
    f"experiment_results/wages/mipro/{model.replace('/', '_')}-mipro-accuracy.txt"
)
with open(txt_path, "w") as f:
    f.write(f"model:        {model}\n")
    f.write(f"llm_accuracy:  {llm_accuracy:.4f}\n")
    f.write(f"sample_size: {sample_size:.4f}\n")
print(f"✅ Plain-text summary written to {txt_path}")
