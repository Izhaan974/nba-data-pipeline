import re
import csv
import time
import json
from pathlib import Path
from datetime import datetime, timedelta

import requests
import pdfplumber

OFFICIAL_INJURY_PAGE = "https://official.nba.com/nba-injury-report-2025-26-season/"
PDF_HOST_PREFIX = "https://ak-static.cms.nba.com/referee/injury/"

STATUSES = ["Out", "Questionable", "Doubtful", "Available", "Probable"]

# Include more common report times (NBA posts multiple daily updates)
COMMON_TIMES = [
    "08_30AM", "09_00AM", "09_15AM", "10_00AM", "10_30AM",
    "11_00AM", "11_30AM", "12_00PM", "12_30PM", "12_45PM",
    "01_00PM", "01_15PM", "01_30PM", "02_00PM", "02_30PM",
    "03_00PM", "03_30PM", "04_00PM", "04_30PM", "05_00PM",
    "05_30PM", "06_00PM", "06_30PM", "07_00PM"
]

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120 Safari/537.36",
    "Accept": "text/html,application/pdf,*/*",
}

MATCHUP_RE = re.compile(r"\b([A-Z]{2,3}@[A-Z]{2,3})\b")
DATE_RE = re.compile(r"\b\d{2}/\d{2}/\d{4}\b")
TIME_ET_RE = re.compile(r"\b\d{1,2}:\d{2}\s*\(ET\)\b")

def requests_get_with_retries(url: str, timeout: int = 30, retries: int = 3):
    last_err = None
    with requests.Session() as s:
        s.headers.update(HEADERS)
        for attempt in range(1, retries + 1):
            try:
                return s.get(url, timeout=timeout)
            except Exception as e:
                last_err = e
                print(f"⚠️ GET failed (attempt {attempt}/{retries}): {e}")
                time.sleep(1.0 * attempt)
    raise last_err

def requests_head_ok(url: str, timeout: int = 15) -> bool:
    try:
        r = requests.head(url, headers=HEADERS, timeout=timeout, allow_redirects=True)
        return 200 <= r.status_code < 400
    except Exception:
        return False

def download_bytes(url: str):
    r = requests_get_with_retries(url, timeout=35, retries=2)
    r.raise_for_status()
    return r.content

def extract_all_text_from_bytes(pdf_bytes: bytes) -> str:
    tmp = Path("injuries") / "_tmp_injury_report.pdf"
    tmp.write_bytes(pdf_bytes)
    chunks = []
    with pdfplumber.open(str(tmp)) as pdf:
        for page in pdf.pages:
            chunks.append(page.extract_text() or "")
    return "\n".join(chunks)

def normalize_spaces(s: str) -> str:
    return " ".join((s or "").split())

def has_status(text: str) -> str | None:
    for s in STATUSES:
        if re.search(rf"\b{s}\b", text):
            return s
    return None

def parse_buffer_line(buf: str):
    buf = normalize_spaces(buf)
    m = MATCHUP_RE.search(buf)
    if not m:
        return None
    matchup = m.group(1)

    status = has_status(buf)
    if not status:
        return None

    game_date = ""
    game_time_et = ""
    md = DATE_RE.search(buf)
    if md:
        game_date = md.group(0)
    mt = TIME_ET_RE.search(buf)
    if mt:
        game_time_et = mt.group(0)

    rest = buf.split(matchup, 1)[1].strip()
    tokens = rest.split()

    status_idx = None
    for i, tok in enumerate(tokens):
        if tok == status:
            status_idx = i
            break
    if status_idx is None or status_idx == 0:
        return None

    player_start = None
    for i, tok in enumerate(tokens[:status_idx]):
        if "," in tok:
            player_start = i
            break
    if player_start is None:
        return None

    team = " ".join(tokens[:player_start]).strip()
    player = " ".join(tokens[player_start:status_idx]).strip()
    reason = " ".join(tokens[status_idx + 1:]).strip()

    return {
        "game_date": game_date,
        "game_time_et": game_time_et,
        "matchup": matchup,
        "team": team,
        "player": player,
        "status": status,
        "reason": reason
    }

def parse_injuries_multiline(text: str):
    rows = []
    lines = [normalize_spaces(x) for x in text.splitlines() if normalize_spaces(x)]

    buf = ""
    buffering = False

    for line in lines:
        low = line.lower()
        if low.startswith("injury report") or low.startswith("game date") or low.startswith("page "):
            continue

        if MATCHUP_RE.search(line):
            if buf:
                parsed = parse_buffer_line(buf)
                if parsed:
                    rows.append(parsed)
            buf = line
            buffering = True
            continue

        if buffering:
            buf = normalize_spaces(buf + " " + line)
            if has_status(buf):
                parsed = parse_buffer_line(buf)
                if parsed:
                    rows.append(parsed)
                buf = ""
                buffering = False

    if buf:
        parsed = parse_buffer_line(buf)
        if parsed:
            rows.append(parsed)

    return rows

def score_report(text: str, rows: list[dict]) -> tuple:
    """
    Score report quality:
    - More parsed injury rows is better
    - Fewer NOTYETSUBMITTED is better
    """
    notyet = len(re.findall(r"NOTYETSUBMITTED", text, flags=re.IGNORECASE))
    return (len(rows), -notyet)

def candidate_urls(days_back: int = 1):
    today = datetime.now().date()
    for d in range(days_back + 1):
        date_str = (today - timedelta(days=d)).strftime("%Y-%m-%d")
        for t in COMMON_TIMES:
            yield f"{PDF_HOST_PREFIX}Injury-Report_{date_str}_{t}.pdf"

def main():
    out_dir = Path("injuries")
    out_dir.mkdir(exist_ok=True)

    pdf_path = out_dir / "latest_injury_report.pdf"
    csv_path = out_dir / "injuries_today.csv"
    debug_txt = out_dir / "debug_extracted_text.txt"
    meta_path = out_dir / "report_meta.json"

    print("Searching for the best available injury report (today/yesterday)...")

    best = None  # (score_tuple, url, text, rows, pdf_bytes)

    for url in candidate_urls(days_back=1):
        if not requests_head_ok(url):
            continue

        try:
            pdf_bytes = download_bytes(url)
            text = extract_all_text_from_bytes(pdf_bytes)
            rows = parse_injuries_multiline(text)
            sc = score_report(text, rows)
            notyet_count = -sc[1]

            print(f"Candidate: {url.split('/')[-1]}  -> rows={len(rows)}, NOTYETSUBMITTED={notyet_count}")

            if best is None or sc > best[0]:
                best = (sc, url, text, rows, pdf_bytes)
        except Exception as e:
            print(f"⚠️ Skipping candidate (error): {url.split('/')[-1]}  ({e})")
            continue

    if best is None:
        print("❌ Could not find any accessible injury report PDFs in the last 2 days.")
        print("Tip: Try again later, or check your internet connection.")
        return

    sc, url, text, rows, pdf_bytes = best
    chosen_filename = url.split("/")[-1]
    notyet = len(re.findall(r"NOTYETSUBMITTED", text, flags=re.IGNORECASE))

    print("\n✅ Chosen best report:", url)

    # Save chosen PDF + debug text
    pdf_path.write_bytes(pdf_bytes)
    debug_txt.write_text(text, encoding="utf-8")

    # Save injuries CSV
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["game_date","game_time_et","matchup","team","player","status","reason"]
        )
        writer.writeheader()
        writer.writerows(rows)

    # Save metadata
    meta = {
        "chosen_url": url,
        "chosen_filename": chosen_filename,
        "rows_parsed": len(rows),
        "notyet_count": notyet,
        "generated_at_local": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print(f"✅ Saved: {csv_path} ({len(rows)} rows)")
    print(f"📝 Saved report metadata: {meta_path}")
    if len(rows) < 20:
        print(f"⚠️ Warning: report seems sparse (rows={len(rows)}). Teams may not have submitted yet.")
    if notyet > 0:
        print(f"⚠️ Note: NOTYETSUBMITTED appears {notyet} times in this report.")
    print("Tip: Rerun closer to tipoff for the most complete info.")

if __name__ == "__main__":
    main()
