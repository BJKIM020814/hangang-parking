"""여의도 한강공원 1·3주차장 주차가능대수를 한 번 읽어 날짜별 CSV에 이어 쓴다."""
import csv
import html
import re
import sys
import time
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

URL = "https://www.ihangangpark.kr/parking/region/region8"
LOTS = ["여의도1주차장", "여의도3주차장"]
KST = timezone(timedelta(hours=9))
HEADER = ["수집시각", "정보제공시간", "주차장명", "주차가능대수", "주차구획수"]


def fetch():
    for attempt in range(1, 4):
        try:
            req = urllib.request.Request(URL, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=30) as r:
                return r.read().decode("utf-8", errors="replace")
        except OSError as e:
            print(f"{attempt}번째 접속 실패: {e}", file=sys.stderr)
            if attempt == 3:
                raise
            time.sleep(10)


def text(fragment):
    return " ".join(html.unescape(re.sub(r"<[^>]+>", " ", fragment)).split())


def parse(page):
    page = re.sub(r"<!--.*?-->", "", page, flags=re.S)
    m = re.search(r"\d{1,2}:\d{2}:\d{2}\s*[AP]M", text(page))
    shown_at = m.group() if m else ""
    found = {}
    for row in re.findall(r"<tr\b.*?</tr>", page, flags=re.S | re.I):
        cells = [text(c) for c in re.findall(r"<td\b[^>]*>(.*?)</td>", row, flags=re.S | re.I)]
        # 열 순서: 주차장명, 주소, 길찾기, 주차가능대수, 주차구획수, 면적
        if len(cells) == 6 and cells[0] in LOTS and cells[0] not in found:
            found[cells[0]] = [int(c.replace(",", "")) for c in cells[3:5]]
    missing = [lot for lot in LOTS if lot not in found]
    if missing:
        raise SystemExit(f"페이지에서 값을 찾지 못함: {missing}")
    return shown_at, found


def main():
    shown_at, found = parse(fetch())
    now = datetime.now(KST)
    path = Path("data") / f"{now:%Y-%m-%d}.csv"
    path.parent.mkdir(exist_ok=True)
    is_new = not path.exists()
    with path.open("a", encoding="utf-8-sig" if is_new else "utf-8", newline="") as f:
        w = csv.writer(f)
        if is_new:
            w.writerow(HEADER)
        for lot in LOTS:
            row = [f"{now:%Y-%m-%d %H:%M:%S}", shown_at, lot, *found[lot]]
            w.writerow(row)
            print(row)


if __name__ == "__main__":
    main()
