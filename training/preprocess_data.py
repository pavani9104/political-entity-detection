import json
import re
import nltk
from bs4 import BeautifulSoup
from pathlib import Path

# nltk.download("punkt")

input_file = Path("raw_scraped_political_news_articles")
output_file = Path("processed_political_news_articles")

def clean_text(text: str) -> str:
    if not text:
        return ""
    text = BeautifulSoup(text, "html.parser").get_text()  
    text = re.sub(r"\s+", " ", text)                
    return text.strip()

processed = []

with input_file.open("r", encoding="utf-8") as f:
    for line in f:
        try:
            entry = json.loads(line)
        except json.JSONDecodeError:
            continue

        title = clean_text(entry.get("title", ""))
        body = clean_text(entry.get("body", ""))
        full_text = f"{title}. {body}" if title else body
        sentences = nltk.sent_tokenize(full_text)

        processed.append({
            "sentences": sentences
        })

# --- Save output to JSONL ---
with output_file.open("w", encoding="utf-8") as f:
    for item in processed:
        f.write(json.dumps(item, ensure_ascii=False) + "\n")
