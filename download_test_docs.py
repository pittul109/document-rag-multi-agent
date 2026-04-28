"""Download a small set of public-domain PDFs into ./docs/ for testing."""

import urllib.request
from pathlib import Path

DOCS_DIR = Path("docs")

# Publicly available arXiv papers (direct PDF links)
TEST_DOCS = [
    {
        "url": "https://arxiv.org/pdf/1706.03762",
        "filename": "attention_is_all_you_need.pdf",
        "description": "Attention Is All You Need (Transformer paper)",
    },
    {
        "url": "https://arxiv.org/pdf/1810.04805",
        "filename": "bert.pdf",
        "description": "BERT: Pre-training of Deep Bidirectional Transformers",
    },
    {
        "url": "https://arxiv.org/pdf/2005.14165",
        "filename": "gpt3.pdf",
        "description": "Language Models are Few-Shot Learners (GPT-3)",
    },
    {
        "url": "https://arxiv.org/pdf/2302.13971",
        "filename": "llama.pdf",
        "description": "LLaMA: Open and Efficient Foundation Language Models",
    },
]


def download() -> None:
    DOCS_DIR.mkdir(exist_ok=True)

    for doc in TEST_DOCS:
        dest = DOCS_DIR / doc["filename"]
        if dest.exists():
            print(f"  skip  {doc['filename']} (already exists)")
            continue

        print(f"  fetch {doc['description']}")
        try:
            headers = {"User-Agent": "Mozilla/5.0"}
            req = urllib.request.Request(doc["url"], headers=headers)
            with urllib.request.urlopen(req, timeout=30) as resp, open(dest, "wb") as f:
                f.write(resp.read())
            print(f"        saved → {dest}")
        except Exception as e:
            print(f"        ERROR: {e}")

    print(f"\nDone. PDFs in ./{DOCS_DIR}/")


if __name__ == "__main__":
    download()
