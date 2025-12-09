
from dotenv import load_dotenv
import os
from lib import pipeline


load_dotenv()
api_key = os.getenv("API_KEY")
# api_key = os.getenv("SCALEWAY_API_TOKEN")

pdf_path = "data/examples/558403.pdf"

print(pipeline(pdf_path, api_key))