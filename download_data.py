"""Download the Kaggle Housing dataset."""
import os
import requests
import zipfile
import io
from dotenv import load_dotenv

load_dotenv()

KAGGLE_API_TOKEN = os.getenv("KAGGLE_API_TOKEN")
if not KAGGLE_API_TOKEN:
    raise RuntimeError("KAGGLE_API_TOKEN not set. Add it to your .env file.")

url = "https://www.kaggle.com/api/v1/datasets/download/yasserh/housing-prices-dataset"
headers = {"Authorization": f"Bearer {KAGGLE_API_TOKEN}"}

print("Downloading dataset from Kaggle...")
r = requests.get(url, headers=headers, stream=True)
print(f"Status: {r.status_code}")

if r.status_code == 200:
    z = zipfile.ZipFile(io.BytesIO(r.content))
    z.extractall("data/")
    print(f"Extracted: {z.namelist()}")
else:
    print(f"Error: {r.text[:300]}")
