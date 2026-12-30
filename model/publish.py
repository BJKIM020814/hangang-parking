"""예측해서 Supabase 의 parking_prediction 표에 저장한다 (GitHub Actions collect.yml 이 수집 뒤에 실행)

  python publish.py --dry-run                          저장하지 않고 넣을 행만 보여준다 (키 필요 없음)
  python publish.py --dry-run --now "2026-12-30 09:05"  그 시각까지의 실측만 써서 시험
  python publish.py                                    저장. 환경변수 SUPABASE_URL, SUPABASE_SERVICE_ROLE_KEY 필요

- 6시간까지는 10분 단위 도착예측, 그 뒤 72시간까지는 1시간 단위 예측을 10분 간격으로 이어서 채운다
- 새 예측을 넣은 뒤 같은 주차장·같은 시각의 이전 예측을 지워 한 시각에 한 행만 남긴다. 이미 지난 시각은 건드리지 않는다
- 실측이 30분 넘게 늦으면 저장하지 않는다
"""
import argparse, json, os, sys, urllib.error, urllib.parse, urllib.request

import numpy as np
import pandas as pd

import forecast as fc

TABLE, STEP = "parking_prediction", pd.Timedelta(minutes=10)
iso = lambda t: t.isoformat() + "+09:00"


def say(text):
    print(text, flush=True)
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as o: o.write(text + "\n\n")


def make_rows(lot, r, made, until):
    """forecast() 결과 → 표에 넣을 행. made: 예측을 만든 시각, until: 학습에 쓴 마지막 날"""
    near = {pd.Timestamp(x["도착시각"]): x["예측_주차가능대수"] for x in r["도착예측"]}
    last = max(near) if near else pd.Timestamp(r["마지막실측시각"])
    far = {t: x["예측_주차가능대수"] for x in r["72시간예측"] if (t := pd.Timestamp(x["시각"])) > last}
    s = pd.Series(near | far, dtype=float).sort_index()
    grid = pd.date_range(s.index[0], s.index[-1], freq=STEP)
    s = pd.Series(np.interp(grid.astype("int64"), s.index.astype("int64"), s.to_numpy()), index=grid)
    s = s[s.index > made]                                        # 이미 지난 시각은 앞서 넣은 예측을 남긴다
    cap = int(r["최대_주차가능대수"])
    return [{"parking_id": f"parking-{lot}", "target_at": iso(t), "generated_at": iso(made), "capacity": cap,
             "available": int(min(max(round(v), 0), cap)), "model_version": f"parking{lot}-{until}"} for t, v in s.items()]


def check_rows(rows, r):
    """행 수, 빈 시각, 중복, 범위 확인. 이상하면 오류를 내서 저장하지 않는다"""
    t = pd.DatetimeIndex([x["target_at"][:19] for x in rows])
    end = pd.Timestamp(r["마지막실측시각"]).floor("h") + pd.Timedelta(hours=72)
    hours = pd.DatetimeIndex([x["시각"] for x in r["72시간예측"]])
    info = {"행": len(rows), "빈 시각": len(pd.date_range(t[0], end, freq=STEP).difference(t)) if len(t) else -1, "중복": int(t.duplicated().sum()),
            "1시간 예측 빠짐": 72 - len(hours), "10분 단위 아님": int((t.minute % 10 != 0).sum() + (t.second != 0).sum()),
            "범위 밖": sum(not 0 <= x["available"] <= x["capacity"] for x in rows)}
    if not rows or any(v for k, v in info.items() if k != "행"): raise ValueError(f"넣을 행이 이상합니다: {info}")
    return info


def request(method, query, body=None, prefer="return=minimal"):
    """Supabase REST 호출. 오류가 나도 주소와 키는 출력하지 않는다"""
    url, key = os.environ["SUPABASE_URL"].strip().rstrip("/"), os.environ["SUPABASE_SERVICE_ROLE_KEY"].strip()
    if not url.startswith("https://"): raise RuntimeError("SUPABASE_URL 은 https:// 로 시작해야 합니다")
    head = {"apikey": key, "Content-Type": "application/json", "Prefer": prefer, "User-Agent": "parking-forecast"}
    if key.startswith("eyJ"): head["Authorization"] = f"Bearer {key}"                    # 예전 방식(JWT) 키. 새 sb_secret_ 키는 apikey 만 쓴다
    q = urllib.request.Request(f"{url.removesuffix('/rest/v1')}/rest/v1/{TABLE}?{urllib.parse.urlencode(query)}", method=method, headers=head,
                               data=None if body is None else json.dumps(body).encode())
    try:
        with urllib.request.urlopen(q, timeout=30) as a: return dict(a.headers)
    except urllib.error.HTTPError as e: msg = f"Supabase {method} 실패 (HTTP {e.code}): {e.read().decode('utf-8', 'replace')[:300].replace(key, '***')}"
    except OSError as e: msg = f"Supabase {method} 연결 실패: {type(e).__name__}"
    raise RuntimeError(msg)


def save(rows):
    """넣기 → 같은 시각의 이전 예측 지우기 → 한 시각에 한 행인지 세어 보기"""
    span = [("parking_id", f"eq.{rows[0]['parking_id']}"), ("target_at", f"gte.{rows[0]['target_at']}"), ("target_at", f"lte.{rows[-1]['target_at']}")]
    request("POST", [("on_conflict", "parking_id,target_at,generated_at")], rows, "return=minimal,resolution=merge-duplicates")
    request("DELETE", span + [("generated_at", f"lt.{rows[0]['generated_at']}")])
    head = request("HEAD", span + [("select", "target_at")], prefer="count=exact")
    n = next((v for k, v in head.items() if k.lower() == "content-range"), "/?").split("/")[-1]
    if n != str(len(rows)): raise RuntimeError(f"저장한 뒤 행 수가 다릅니다: 넣은 행 {len(rows)}, 표에 있는 행 {n}")


def main(dry, now, out):
    failed, saved, every = 0, 0, []
    for lot in fc.LOTS:
        name = fc.LOTS[lot]["name"]
        if not (fc.HERE / f"models/parking_lot{lot}.joblib").exists():
            say(f"{name}: 학습된 모델이 아직 없어 건너뜁니다")
            continue
        try:
            r = fc.forecast(lot, now)
            made = (fc.now_kst() if now is None else pd.Timestamp(now)).floor("s")
            info = fc._cache[lot][1].m["info"]
            rows = make_rows(lot, r, made, info.get("학습자료_마지막날", info["평일_마지막날"]))
            if r["실측지연"]:
                say(f"::warning::{name}: 마지막 실측이 {r['마지막실측시각']} 로 30분 넘게 늦어 저장하지 않습니다")
                continue
            note = check_rows(rows, r)
            if not dry: save(rows)
            every += rows; saved += 1
            say(f"{name}: {'시험 (저장 안 함)' if dry else '저장'} / {r['날구분']} / 마지막 실측 {r['마지막실측시각']} {r['지금_주차가능대수']}대 / {rows[0]['target_at']} ~ {rows[-1]['target_at']} / {rows[0]['model_version']} / {note}")
        except Exception as e:
            failed += 1
            say(f"::error::{name} 예측 저장 실패: {type(e).__name__}: {e}")
    if dry and every:
        d = pd.DataFrame(every)
        for k, g in d.groupby("parking_id"): print(f"\n[{k}] 앞 3행, 뒤 3행\n" + pd.concat([g.head(3), g.tail(3)]).to_string(index=False))
        print("\n하루에 웹이 읽는 행 (두 주차장):", d["target_at"].str[:10].value_counts().sort_index().to_dict())
    if out: open(out, "w", encoding="utf-8").write(json.dumps(every, ensure_ascii=False, indent=1))
    return failed


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    a = argparse.ArgumentParser()
    a.add_argument("--dry-run", action="store_true"); a.add_argument("--now", help="시험용. --dry-run 과 함께만 쓴다"); a.add_argument("--out", help="넣을 행을 JSON 파일로도 저장")
    a = a.parse_args()
    if a.now and not a.dry_run: sys.exit("--now 는 --dry-run 과 함께만 쓸 수 있습니다")
    if not a.dry_run and not (os.environ.get("SUPABASE_URL", "").strip() and os.environ.get("SUPABASE_SERVICE_ROLE_KEY", "").strip()):
        say("::warning::SUPABASE_URL 또는 SUPABASE_SERVICE_ROLE_KEY 가 없어 예측 저장을 건너뜁니다")
        sys.exit(0)
    sys.exit(1 if main(a.dry_run, a.now, a.out) else 0)
