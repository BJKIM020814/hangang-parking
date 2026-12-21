"""여의도 한강공원 1·3주차장 주차가능대수를 한 번 읽어 날짜별 CSV에 이어 쓴다."""
import csv
import html
import re
import ssl
import subprocess
import sys
import time
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import urlsplit

URL = "https://www.ihangangpark.kr/parking/region/region8"
LOTS = ["여의도1주차장", "여의도3주차장"]
KST = timezone(timedelta(hours=9))
HEADER = ["수집시각", "정보제공시간", "주차장명", "주차가능대수", "주차구획수"]


def openssl(data, *args):
    return subprocess.run(["openssl", *args], input=data, capture_output=True).stdout.decode(errors="replace")


def read_certs(data):
    """내려받은 파일에서 인증서를 꺼낸다. DER, PEM, PKCS#7 묶음(.p7b/.p7c)을 모두 처리한다."""
    out = data.decode("latin-1")
    if "-----BEGIN CERTIFICATE-----" not in out:
        out = (openssl(data, "x509", "-inform", "DER")
               or openssl(data, "pkcs7", "-inform", "DER", "-print_certs")
               or openssl(data, "pkcs7", "-inform", "PEM", "-print_certs"))
    pems = re.findall(r"-----BEGIN CERTIFICATE-----.*?-----END CERTIFICATE-----", out, flags=re.S)
    return [ssl.PEM_cert_to_DER_cert(p) for p in pems]


def is_root(der):
    names = openssl(der, "x509", "-inform", "DER", "-noout", "-subject", "-issuer").splitlines()
    return names[0].split("=", 1)[1].strip() == names[1].split("=", 1)[1].strip()


def make_context():
    """사이트가 빠뜨린 중간 인증서를 내려받아 채운다. 최종 검증은 시스템의 루트 인증서로 한다."""
    ctx = ssl.create_default_context()
    # 내려받은 중간 인증서 자체를 신뢰하지 않고, 반드시 루트까지 이어지는지 확인
    ctx.verify_flags &= ~ssl.VERIFY_X509_PARTIAL_CHAIN
    u = urlsplit(URL)
    leaf = ssl.get_server_certificate((u.hostname, u.port or 443), timeout=30)
    queue, seen = [ssl.PEM_cert_to_DER_cert(leaf)], set()
    while queue and len(seen) < 6:
        info = openssl(queue.pop(0), "x509", "-inform", "DER", "-noout", "-text")
        for url in re.findall(r"CA Issuers - URI:(http\S+)", info):
            if url in seen:
                continue
            seen.add(url)
            try:
                with urllib.request.urlopen(url, timeout=30) as r:
                    data = r.read()
            except OSError as e:
                print(f"인증서 다운로드 실패: {url} ({e})", file=sys.stderr)
                continue
            certs = [c for c in read_certs(data) if not is_root(c)]  # 루트는 추가하지 않음
            print(f"인증서 {url}: {len(data)}바이트, 중간 인증서 {len(certs)}개, 앞부분 {data[:24]!r}",
                  file=sys.stderr)
            for c in certs:
                ctx.load_verify_locations(cadata=c)
                queue.append(c)
    return ctx


def fetch():
    for attempt in range(1, 4):
        try:
            req = urllib.request.Request(URL, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=30, context=make_context()) as r:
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
