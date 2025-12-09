import modal
from dotenv import load_dotenv
import os
import subprocess
from lib.config import PIXTRAL_MODEL_NAME, MODAL_PIXTRAL_APP_NAME, MODAL_PIXTRAL_FUNCTION_NAME


load_dotenv()

API_KEY = os.getenv("API_KEY")

vllm_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "vllm==0.8.4",
        "huggingface_hub[hf_transfer]==0.30.2",
        "flashinfer-python==0.2.5",  # pinning, very unstable
        extra_index_url="https://flashinfer.ai/whl/cu124/torch2.6",
    )
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "1"})
    .env({"VLLM_USE_V1": "1"})
    .add_local_python_source("lib")
)

# https://neuralmagic.com/blog/4x-faster-vision-language-models-with-quantization/

hf_cache_vol = modal.Volume.from_name("huggingface-cache", create_if_missing=True)
vllm_cache_vol = modal.Volume.from_name("vllm-cache", create_if_missing=True)

app = modal.App(MODAL_PIXTRAL_APP_NAME)

N_GPU = 1
VLLM_PORT = 8000

MINUTES = 60


@app.function(
    name=MODAL_PIXTRAL_FUNCTION_NAME,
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
@modal.web_server(port=VLLM_PORT, startup_timeout=7 * MINUTES)
def serve():
    cmd = [
        "vllm",
        "serve",
        "--uvicorn-log-level=info",
        PIXTRAL_MODEL_NAME,
        "--host",
        "0.0.0.0",
        "--port",
        str(VLLM_PORT),
        "--api-key",
        API_KEY,
        "--max-model-len",
        "10000",  
        "--chat-template-content-format",  
        "string",  
        "--limit-mm-per-prompt",  
        "image=4",
        "--trust-remote-code",
    ]

    subprocess.Popen(" ".join(cmd), shell=True)



# Apr 16  10:38:32.175
# 	INFO 04-16 08:38:32 [kv_cache_utils.py:634] GPU KV cache size: 192,992 tokens
# Apr 16  10:38:32.180
# 	INFO 04-16 08:38:32 [kv_cache_utils.py:637] Maximum concurrency for 30,000 tokens per request: 6.43x
