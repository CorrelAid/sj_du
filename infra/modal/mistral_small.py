import modal
from dotenv import load_dotenv
import os
import subprocess
from lib.config import MISTRAL_SMALL_MODEL_NAME, MODAL_MISTRAL_SMALL_APP_NAME, MODAL_MISTRAL_SMALL_FUNCTION_NAME


load_dotenv()

API_KEY = os.getenv("API_KEY")

vllm_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "vllm==0.8.3",
        "huggingface_hub[hf_transfer]==0.30.2",
        "flashinfer-python==0.2.5",
        extra_index_url="https://flashinfer.ai/whl/cu124/torch2.6",
    )
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "1"})
    .env({"VLLM_USE_V1": "1"})
    .add_local_python_source("lib")
)

# https://neuralmagic.com/blog/4x-faster-vision-language-models-with-quantization/

hf_cache_vol = modal.Volume.from_name("huggingface-cache", create_if_missing=True)
vllm_cache_vol = modal.Volume.from_name("vllm-cache", create_if_missing=True)

app = modal.App(MODAL_MISTRAL_SMALL_APP_NAME)

N_GPU = 1
VLLM_PORT = 8000

MINUTES = 60


@app.function(
    name=MODAL_MISTRAL_SMALL_FUNCTION_NAME,
    secrets=[modal.Secret.from_dotenv(__file__)],
    image=vllm_image,
    gpu=f"L40S:{N_GPU}",
    scaledown_window=10 * MINUTES,
    volumes={
        "/root/.cache/huggingface": hf_cache_vol,
        "/root/.cache/vllm": vllm_cache_vol,
    },
)
@modal.concurrent(max_inputs=100)
@modal.web_server(port=VLLM_PORT, startup_timeout=10 * MINUTES)
def serve():
    cmd = [
        "vllm",
        "serve",
        "--uvicorn-log-level=info",
        MISTRAL_SMALL_MODEL_NAME,
        "--host",
        "0.0.0.0",
        "--port",
        str(VLLM_PORT),
        "--api-key",
        API_KEY,
        "--max-model-len",
        "5000",
        "--limit-mm-per-prompt",
        "image=4",
        # "--tensor-parallel-size",
        # "2"
    ]

    subprocess.Popen(" ".join(cmd), shell=True)



# Apr 21  21:27:06.411
# 	INFO 04-21 19:27:06 [kv_cache_utils.py:578] GPU KV cache size: 134,208 tokens
# INFO 04-21 19:27:06 [kv_cache_utils.py:581] Maximum concurrency for 5,000 tokens per request: 26.84x
