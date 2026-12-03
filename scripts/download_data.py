"""Download the real UNSW-NB15 CSV (official training partition, 175,341 records)
from the public Hugging Face mirror Mouwiya/UNSW-NB15."""
import hashlib, sys, urllib.request
from pathlib import Path

URL = "https://huggingface.co/datasets/Mouwiya/UNSW-NB15/resolve/main/UNSW_NB15_training-set.csv"
SHA256 = "bec7dd5ec88dc2a0ccc7a07879d338395ed7421750f675fd0339e07dfe0648fa"
dest = Path(__file__).resolve().parent.parent / "data" / "UNSW_NB15_training-set.csv"
dest.parent.mkdir(exist_ok=True)
if not dest.exists():
    print("downloading", URL); urllib.request.urlretrieve(URL, dest)
h = hashlib.sha256(dest.read_bytes()).hexdigest()
print("sha256", h, "OK" if h == SHA256 else "MISMATCH (file differs from the one used for the reported results)")
sys.exit(0 if h == SHA256 else 1)
