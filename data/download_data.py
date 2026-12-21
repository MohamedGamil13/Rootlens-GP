# Before Running The Code make sure Hugging face is installed
# install Command : pip install huggingface_hub (run it in the terminal)
from huggingface_hub import snapshot_download

print("Load Data From RE2 .....")

snapshot_download(
    repo_id="phamquiluan/RCAEval",
    repo_type="dataset",
    allow_patterns="re2*",
    local_dir="data",
)

print("Data Downloaded Successfully")
