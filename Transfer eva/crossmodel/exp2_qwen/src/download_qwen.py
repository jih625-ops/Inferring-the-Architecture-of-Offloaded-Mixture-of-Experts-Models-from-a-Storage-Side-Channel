import sys
from huggingface_hub import snapshot_download
dst = sys.argv[1]
p = snapshot_download(
    repo_id="Qwen/Qwen1.5-MoE-A2.7B",
    local_dir=dst,
    allow_patterns=["*.safetensors", "*.json", "*.txt", "tokenizer*", "merges*", "vocab*"],
)
print("downloaded to", p)
