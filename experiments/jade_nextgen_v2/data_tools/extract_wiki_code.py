# =============================================================================
# JADE NextGen v2 — Wikipedia ID & Code Alpaca SFT Extractor
# Extracts untruncated, clean Q&A pairs from:
# 1. Indonesian Wikipedia Parquet (data/data/wikipedia/20231101.id)
# 2. Code Alpaca 20k JSON (data/data/code/code_alpaca_20k.json)
# =============================================================================
import json
import os
import re
import pyarrow.parquet as pq

OUTPUT_DIR = "experiments/jade_nextgen_v2/data"
WIKI_PARQUET = "data/data/wikipedia/20231101.id/train-00000-of-00003.parquet"
CODE_ALPACA = "data/data/code/code_alpaca_20k.json"
OUTPUT_FILE = os.path.join(OUTPUT_DIR, "wiki_code_extracted_sft.jsonl")


def clean_wiki_text(text, max_len=1200):
    """
    Extract a cohesive opening summary from Wikipedia article,
    ensuring it ends cleanly on a full sentence punctuation.
    """
    # Remove excessive whitespace, section markers, citation numbers
    text = re.sub(r"\[\d+\]", "", text)
    text = re.sub(r"\n+", "\n\n", text).strip()
    
    # Take first paragraphs up to max_len
    if len(text) > max_len:
        cutoff = text[:max_len]
        # Find last sentence end
        last_dot = max(cutoff.rfind(". "), cutoff.rfind(".\n"))
        if last_dot > 200:
            return cutoff[:last_dot + 1].strip()
        else:
            return None
    
    if text.endswith("."):
        return text
    return None


def extract_wiki_samples(limit=150):
    samples = []
    print(f"Reading Indonesian Wikipedia Parquet: {WIKI_PARQUET}...")
    table = pq.read_table(WIKI_PARQUET, columns=["title", "text"])
    titles = table["title"]
    texts = table["text"]
    num_rows = table.num_rows

    step = max(1, num_rows // 500)
    for i in range(0, num_rows, step):
        if len(samples) >= limit:
            break
        title = titles[i].as_py()
        raw_text = texts[i].as_py()

        # Filter out meta pages, disambiguations, lists, and dates
        if not title or ":" in title or "Daftar" in title or len(title) < 3:
            continue
        if len(raw_text) < 400:
            continue

        clean_summary = clean_wiki_text(raw_text)
        if clean_summary and len(clean_summary) >= 180:
            prompt = f"Jelaskan tentang {title}."
            cot = f"<think>\nMenganalisis dan menyusun rangkuman ensiklopedis mengenai {title} dalam bahasa Indonesia yang baku dan informatif.\n</think>\n"
            response = cot + f"**{title}**\n\n{clean_summary}"
            
            samples.append({
                "domain": "factual_indonesia",
                "prompt": prompt,
                "response": response,
                "source": f"wikipedia_id:{title}",
            })

    print(f"[✓] Extracted {len(samples)} clean Wikipedia ID samples.")
    return samples


def extract_code_samples(limit=150):
    samples = []
    if not os.path.exists(CODE_ALPACA):
        print(f"[!] Code Alpaca file not found: {CODE_ALPACA}")
        return samples

    print(f"Reading Code Alpaca: {CODE_ALPACA}...")
    with open(CODE_ALPACA, "r", encoding="utf-8") as f:
        data = json.load(f)

    for item in data[:limit * 3]:
        if len(samples) >= limit:
            break
        instr = item.get("instruction", "").strip()
        inp = item.get("input", "").strip()
        out = item.get("output", "").strip()

        if not instr or not out or len(out) < 20:
            continue

        prompt = instr
        if inp:
            prompt += f"\nInput:\n{inp}"

        cot = f"<think>\nMemahami instruksi pemrograman:\n- Tugas: {instr}\n- Merancang implementasi kode yang efisien, bersih, dan modular.\n</think>\n"
        
        # Format code block cleanly if not already formatted
        if "```" not in out:
            formatted_out = f"Berikut adalah solusinya:\n\n```python\n{out}\n```"
        else:
            formatted_out = f"Berikut adalah solusinya:\n\n{out}"

        response = cot + formatted_out
        samples.append({
            "domain": "coding_concepts",
            "prompt": prompt,
            "response": response,
            "source": "code_alpaca_20k",
        })

    print(f"[✓] Extracted {len(samples)} clean Code Alpaca samples.")
    return samples


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    wiki_samples = extract_wiki_samples(limit=150)
    code_samples = extract_code_samples(limit=150)
    all_samples = wiki_samples + code_samples

    valid_count = 0
    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        for s in all_samples:
            resp = s["response"].strip()
            if resp.endswith((".", "!", "?", "```")) and len(resp) >= 60:
                f.write(json.dumps(s, ensure_ascii=False) + "\n")
                valid_count += 1

    print(f"[✓] Successfully saved {valid_count} extracted samples to {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
