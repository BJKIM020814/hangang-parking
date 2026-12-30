"""한강공원 주차장 일별 이용 현황(서울 열린데이터광장 OA-21084)에서 여의도1·3주차장을 받아
train_data/여의도_1_3주차장_일별_API.csv 에 이어 쓴다. 재학습 전에 auto_train.py 가 부른다

- 인증키는 환경변수 SEOUL_API_KEY 에서 읽고 어디에도 출력하지 않는다
- 자료는 하루 이틀 늦게 올라온다. 못 받은 날까지 거슬러 올라가 채우고, 값이 바뀐 날은 새 값으로 고친다
"""
import json, os, time, urllib.request

import pandas as pd

from forecast import DATA

OUT = DATA / "여의도_1_3주차장_일별_API.csv"
LOTS = ["여의도1주차장", "여의도3주차장"]
COLS = {"DT": "날짜", "PKLT_NM": "주차장명", "PRK_CNTOM": "주차대수", "UTZTN_HR": "이용시간"}
START = pd.Timestamp("2023-01-01")
PAGE = 1000                                                      # 한 번에 최대 1000행 (전체 주차장 약 24일치)


def fetch_page(key, start):
    """start 번째 행부터 PAGE 개 (최신 날짜순). 자료가 더 없으면 빈 목록"""
    url, err = f"http://openapi.seoul.go.kr:8088/{key}/json/TbUseDaystatusView/{start}/{start + PAGE - 1}/", ""
    for _ in range(3):
        try:
            r = json.loads(urllib.request.urlopen(url, timeout=30).read().decode("utf-8"))
            break
        except Exception as e:
            err = str(e).replace(key, "***")                     # 오류 메시지에 인증키가 섞이지 않게
            time.sleep(3)
    else: raise RuntimeError(f"API 연결 실패: {err}")
    if "TbUseDaystatusView" in r: return r["TbUseDaystatusView"]["row"]
    result = r.get("RESULT", {})
    if result.get("CODE") == "INFO-200": return []               # 해당하는 자료 없음
    raise RuntimeError(f"API 오류: {result.get('CODE')} {result.get('MESSAGE', '')}".replace(key, "***"))


def tidy(df):
    df = df[list(COLS.values())].copy()
    df["날짜"] = pd.to_datetime(df["날짜"])
    df = df[df["주차장명"].isin(LOTS) & (df["날짜"] >= START)]
    return df.astype({"주차대수": int, "이용시간": int})


def last_complete(df):
    """두 주차장 모두 자료가 있는 마지막 날"""
    n = df.groupby("날짜")["주차장명"].nunique()
    return n.index[n == len(LOTS)].max()


def collect():
    """새 자료를 받아 저장하고 한 줄 설명을 돌려준다. 실패하면 오류를 내고 파일은 그대로 둔다"""
    key = os.environ.get("SEOUL_API_KEY", "").strip()
    if not key: raise RuntimeError("SEOUL_API_KEY 가 없습니다")
    old = tidy(pd.read_csv(OUT, encoding="utf-8-sig"))
    need, rows, start = last_complete(old), [], 1                # need 까지 거슬러 올라가면 빠진 날이 없다
    while True:
        page = fetch_page(key, start)
        rows += page
        if len(page) < PAGE or pd.to_datetime(page[-1]["DT"]) < need: break
        start += PAGE
    if not rows: raise RuntimeError("API 응답에 자료가 없습니다")
    new = tidy(pd.DataFrame(rows).rename(columns=COLS))
    both = old.merge(new, on=["날짜", "주차장명"], suffixes=("", "_새"))
    changed = int(((both["주차대수"] != both["주차대수_새"]) | (both["이용시간"] != both["이용시간_새"])).sum())
    df = pd.concat([old, new]).drop_duplicates(["날짜", "주차장명"], keep="last").sort_values(["날짜", "주차장명"])
    tmp = OUT.with_suffix(".tmp")                                # 다 쓴 뒤 바꿔 끼운다
    df.to_csv(tmp, index=False, encoding="utf-8-sig", date_format="%Y-%m-%d", lineterminator="\n")
    os.replace(tmp, OUT)
    return f"새로 {len(df) - len(old)}행, 값 바뀜 {changed}행, 마지막 날 {last_complete(df):%Y-%m-%d}"


if __name__ == "__main__":
    try: print(collect())
    except Exception as e: raise SystemExit(f"수집 실패: {e}")
