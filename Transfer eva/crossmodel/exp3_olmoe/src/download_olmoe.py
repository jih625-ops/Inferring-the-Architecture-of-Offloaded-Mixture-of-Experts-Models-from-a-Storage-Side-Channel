import sys
from huggingface_hub import snapshot_download
p=snapshot_download(repo_id="allenai/OLMoE-1B-7B-0924", local_dir=sys.argv[1],
    allow_patterns=["*.safetensors","*.json","*.txt","tokenizer*","merges*","vocab*"])
print("downloaded", p)
