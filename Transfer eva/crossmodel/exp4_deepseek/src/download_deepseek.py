import sys
from huggingface_hub import snapshot_download
p=snapshot_download(repo_id="deepseek-ai/DeepSeek-V2-Lite", local_dir=sys.argv[1],
    allow_patterns=["*.safetensors","*.json","*.txt","tokenizer*","merges*","vocab*"])
print("downloaded", p)
