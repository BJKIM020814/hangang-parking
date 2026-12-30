# 작업자 : 신현진
# 작업일 : 2026-12-30

"""수집한 실제 주차가능대수(data/날짜.csv)를 Supabase 의 parking_actual 표에 저장한다 (GitHub Actions collect.yml 이 수집 뒤에 실행)

  python publish_actual.py --dry-run   저장하지 않고 넣을 행만 보여준다 (키 필요 없음)
  python publish_actual.py             저장. 환경변수 SUPABASE_URL, SUPABASE_SERVICE_ROLE_KEY 필요

- 표가 비어 있으면 data 폴더의 모든 날짜를, 자료가 있으면 마지막 저장 하루 전부터 다시 넣어 빠진 시각을 채운다
- 같은 주차장·같은 시각은 덮어쓰므로 여러 번 실행해도 행이 늘지 않는다
- 수집하지 못한 시각은 추정해서 만들지 않는다
"""
import argparse, csv, json, os, sys, urllib.error, urllib.parse, urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data"
KST = timezone(timedelta(hours=9))
LOTS = {"여의도1주차장": "parking-1", "여의도3주차장": "parking-3"}
BATCH = 500                                                      # 한 번에 보내는 행 수


def read_actual(folder=DATA):
    """CSV → {(주차장, 10분 단위 시각): (주차가능대수, 수집시각)}. 10분 안에 두 번 수집했으면 예측 모델과 같이 앞의 값을 쓴다"""
    found = {}
    for path in sorted(folder.glob("????-??-??.csv")):
        with path.open(encoding="utf-8-sig", newline="") as f:
            for x in csv.DictReader(f):
                try:
                    lot, free = LOTS[x["주차장명"]], int(x["주차가능대수"])
                    at = datetime.strptime(x["수집시각"], "%Y-%m-%d %H:%M:%S").replace(tzinfo=KST)
                except (KeyError, TypeError, ValueError):        # 값이 비었거나 깨진 줄은 건너뛴다
                    continue
                if free >= 0: found.setdefault((lot, at.replace(minute=at.minute // 10 * 10, second=0)), (free, at))
    return found


def request(method, table, query, body=None, prefer="return=minimal"):
    """Supabase REST 호출. 오류가 나도 주소와 키는 출력하지 않는다"""
    url, key = os.environ["SUPABASE_URL"].strip().rstrip("/"), os.environ["SUPABASE_SERVICE_ROLE_KEY"].strip()
    if not url.startswith("https://"): raise RuntimeError("SUPABASE_URL 은 https:// 로 시작해야 합니다")
    head = {"apikey": key, "Content-Type": "application/json", "Prefer": prefer, "User-Agent": "parking-forecast"}
    if key.startswith("eyJ"): head["Authorization"] = f"Bearer {key}"                    # 예전 방식(JWT) 키. 새 sb_secret_ 키는 apikey 만 쓴다
    q = urllib.request.Request(f"{url.removesuffix('/rest/v1')}/rest/v1/{table}?{urllib.parse.urlencode(query)}", method=method, headers=head,
                               data=None if body is None else json.dumps(body).encode())
    try:
        with urllib.request.urlopen(q, timeout=30) as a:
            text = a.read()
            return json.loads(text) if text else None
    except urllib.error.HTTPError as e: msg = f"Supabase {method} 실패 (HTTP {e.code}): {e.read().decode('utf-8', 'replace')[:300].replace(key, '***')}"
    except OSError as e: msg = f"Supabase {method} 연결 실패: {type(e).__name__}"
    raise RuntimeError(msg)


def newest(table, lot, field, order):
    """표에서 이 주차장의 가장 최근 값 하나. 자료가 없으면 None"""
    query = [("select", field), ("parking_id", f"eq.{lot}"), ("order", f"{order}.desc"), ("limit", 1)]
    if table == "parking_prediction": query.append(("model_version", "not.like.parking-*"))     # 옛 모델이 저장한 예측은 뺀다
    got = request("GET", table, query)
    return got[0][field] if got else None


def make_rows(found, lot, since, capacity):
    """표에 넣을 행. capacity 는 예측과 같은 최대 빈자리를 쓰고, 실제값이 더 크면 그 값으로 올린다 (표의 조건: available <= capacity)"""
    return [{"parking_id": lot, "target_at": t.isoformat(), "capacity": max(capacity, free, 1), "available": free, "collected_at": at.isoformat()}
            for (p, t), (free, at) in sorted(found.items()) if p == lot and (since is None or t >= since)]


def main(dry):
    found, failed = read_actual(), 0
    for name, lot in LOTS.items():
        try:
            if dry: since, capacity = None, max((v[0] for k, v in found.items() if k[0] == lot), default=1)
            else:
                last = newest("parking_actual", lot, "target_at", "target_at")
                since = datetime.fromisoformat(last) - timedelta(days=1) if last else None
                capacity = newest("parking_prediction", lot, "capacity", "generated_at") or 1
            rows = make_rows(found, lot, since, capacity)
            if not rows: raise RuntimeError("넣을 실측이 없습니다")
            if not dry:
                for i in range(0, len(rows), BATCH):
                    request("POST", "parking_actual", [("on_conflict", "parking_id,target_at")], rows[i:i + BATCH], "return=minimal,resolution=merge-duplicates")
            print(f"{name}: {'시험 (저장 안 함)' if dry else '저장'} {len(rows)}행 / {rows[0]['target_at']} ~ {rows[-1]['target_at']} / 마지막 실측 {rows[-1]['available']}대", flush=True)
        except Exception as e:                                   # 한 주차장이 실패해도 다른 주차장은 저장한다
            failed += 1
            print(f"::error::{name} 실측 저장 실패: {type(e).__name__}: {e}", flush=True)
    return failed


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    a = argparse.ArgumentParser()
    a.add_argument("--dry-run", action="store_true")
    a = a.parse_args()
    if not a.dry_run and not (os.environ.get("SUPABASE_URL", "").strip() and os.environ.get("SUPABASE_SERVICE_ROLE_KEY", "").strip()):
        print("::warning::SUPABASE_URL 또는 SUPABASE_SERVICE_ROLE_KEY 가 없어 실측 저장을 건너뜁니다")
        sys.exit(0)
    sys.exit(1 if main(a.dry_run) else 0)
