"""여의도한강공원 1·3주차장 예측 (웹·앱 서버에서 쓰는 파일)

  from forecast import forecast
  forecast(1)                지금부터 10분 ~ 6시간 뒤 도착예측 + 72시간 예측 (dict, 그대로 JSON 으로 보낼 수 있음)

  python forecast.py         두 주차장을 예측해 output/forecast_lot1.json, forecast_lot3.json 으로 저장

필요한 것: models/*.joblib, 깃 저장소에 10분마다 쌓이는 실측(data/날짜.csv), 날씨 예보(1시간마다 자동으로 받음)
"""
import argparse, io, json, os, sys, threading, time, urllib.error, urllib.request, warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import joblib
import pandas as pd

from parking_model import DAY, LOTS, MIN, Forecaster

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
DATA = Path(os.environ.get("PARKING_DATA", HERE / "train_data"))                          # 학습 자료 폴더 (train.py)
GIT_DATA = "https://raw.githubusercontent.com/BJKIM020814/hangang-parking/main/data"     # 10분마다 실측이 올라가는 곳
LIVE = os.environ.get("PARKING_LIVE") or (str(HERE.parent / "data") if (HERE.parent / "data").is_dir() else GIT_DATA)   # 같은 저장소 안이면 data 폴더를 바로 읽는다
LIVE_SEC = 60                                                    # 이 시간(초) 안에 다시 부르면 받아 둔 실측을 쓴다
LIVE_DAYS = 10                                                   # 읽는 날수. 연휴가 길어도 마지막 평일이 들어가야 72시간 예측이 된다
WX_FILE = HERE / "cache/weather.json"
WX_URL = ("https://api.open-meteo.com/v1/forecast?latitude=37.57&longitude=126.97&daily=temperature_2m_max,precipitation_sum,snowfall_sum,sunshine_duration"
          "&hourly=temperature_2m,relative_humidity_2m,cloud_cover,wind_speed_10m&wind_speed_unit=ms&timezone=Asia%2FSeoul&past_days=14&forecast_days=7")
STALE_MIN = 30                                                   # 마지막 실측이 이보다 오래되면 지연으로 표시 (분)
_lock, _cache, _live = threading.Lock(), {}, {}


def _replace(path, text):
    """임시 파일에 쓴 뒤 바꿔 끼운다 (읽는 쪽이 반쯤 쓴 파일을 보지 않게)"""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def load_holidays():
    """공휴일 목록. 새해 공휴일은 holidays.json 에 추가한다"""
    return {pd.Timestamp(x) for x in json.loads((HERE / "holidays.json").read_text(encoding="utf-8"))}


def load_weather(offline=False):
    """서울 날씨 예보. 1시간 안에 받은 것이 있으면 그대로 쓰고, 받지 못하면 마지막 예보를 쓴다"""
    fresh = WX_FILE.exists() and time.time() - WX_FILE.stat().st_mtime < 3600
    if not offline and not fresh:
        try:
            text = urllib.request.urlopen(WX_URL, timeout=20).read().decode("utf-8")
            json.loads(text)["hourly"]                           # 정상 응답인지 확인
            _replace(WX_FILE, text)
        except Exception as e:
            if not WX_FILE.exists(): raise RuntimeError("날씨 예보를 받지 못했고 저장된 예보도 없습니다") from e
            print("날씨 예보를 새로 받지 못해 저장된 예보를 씁니다:", e, file=sys.stderr)
    return json.loads(WX_FILE.read_text(encoding="utf-8"))


def read_observed(data, lot):
    """실시간 실측 → 주차가능대수 (10분). 추정으로 채운 칸은 뺀다"""
    name = LOTS[lot]["name"]
    rt = pd.read_csv(Path(data) / f"{name}_실시간.csv", encoding="utf-8-sig")
    log = Path(data) / f"{name}_실시간_채움내역.csv"
    if log.exists():
        g = pd.read_csv(log, encoding="utf-8-sig")
        g = g[g["구분"] == "추정"]
        rt = rt[~(rt["날짜"] + rt["시간대"]).isin(g["날짜"] + g["시간대"])]
    s = pd.Series(rt["주차가능대수"].to_numpy(dtype=float), index=pd.to_datetime(rt["날짜"].str[:10] + " " + rt["시간대"])).dropna()
    return s[~s.index.duplicated()].sort_index()


def now_kst():
    """한국 시각 (서버 시계의 시간대와 상관없이)"""
    return pd.Timestamp.now("Asia/Seoul").tz_localize(None)


def _live_day(d):
    """하루치 실측 파일. 아직 없는 날이면 None"""
    try:
        if not LIVE.startswith("http"): text = (Path(LIVE) / f"{d:%Y-%m-%d}.csv").read_text(encoding="utf-8-sig")
        else: text = urllib.request.urlopen(f"{LIVE}/{d:%Y-%m-%d}.csv", timeout=10).read().decode("utf-8-sig")
    except FileNotFoundError: return None
    except urllib.error.HTTPError as e:
        if e.code == 404: return None
        raise
    return pd.read_csv(io.StringIO(text))


def read_live(lot, now=None):
    """깃 저장소의 실측 → 주차가능대수 (10분). 지난 날 파일은 한 번만 받고, 어제·오늘 파일은 새로 받는다"""
    day = (now_kst() if now is None else pd.Timestamp(now)).normalize()
    days = list(pd.date_range(day - (LIVE_DAYS - 1) * DAY, day))
    old = lambda d: d not in _live or (d >= day - DAY and time.time() - _live[d][0] > LIVE_SEC)
    try:
        need = [d for d in days if old(d)]
        with ThreadPoolExecutor(5) as ex:
            for d, x in zip(need, ex.map(_live_day, need)): _live[d] = time.time(), x
    except OSError as e:                                         # 접속 실패: 받아 둔 것이 있으면 그대로 (오래되면 실측지연으로 표시됨)
        if _live.get(day, (0, None))[1] is None: raise RuntimeError("실측을 받지 못했습니다") from e
    for d in [d for d in list(_live) if d < days[0]]: _live.pop(d, None)
    got = [_live[d][1] for d in days if d in _live and _live[d][1] is not None]
    if not got: raise ValueError(f"{day:%Y-%m-%d} 무렵의 실측 파일이 없습니다: {LIVE}")
    df = pd.concat(got)
    x = df[df["주차장명"] == LOTS[lot]["name"]]
    s = pd.Series(x["주차가능대수"].to_numpy(dtype=float), index=pd.to_datetime(x["수집시각"]).dt.floor("10min")).dropna()
    return s[~s.index.duplicated()].sort_index()


def _forecaster(lot, offline):
    """모델·예보·공휴일 파일이 바뀌었을 때만 다시 준비한다"""
    wx = load_weather(offline)
    files = [HERE / f"models/parking_lot{lot}.joblib", WX_FILE, HERE / "holidays.json"]
    key = tuple(f.stat().st_mtime_ns for f in files)
    if _cache.get(lot, (None,))[0] != key:
        _cache[lot] = key, Forecaster(joblib.load(files[0]), wx, load_holidays())
    return _cache[lot][1]


def forecast(lot, now=None, minutes=range(10, 361, 10), hours=72, observed=None, offline=False):
    """lot: 1 또는 3. now 를 주면 그 시각까지의 실측만 써서 예측한다
    observed: 주차가능대수 Series(시각 인덱스)를 직접 넘길 때. 없으면 깃 저장소의 실측을 읽는다"""
    with _lock:
        f = _forecaster(lot, offline)
    free = read_live(lot, now) if observed is None else observed
    if now is not None: free = free[free.index <= pd.Timestamp(now)]
    if free.empty: raise ValueError("실측이 없어 예측할 수 없습니다")
    cars = (f.cap - free).clip(lower=0)
    last = cars.index[-1]
    near, info = f.arrival(cars, last, minutes)
    far = f.hours72(cars, last, hours)

    def state(v): return "만차" if v <= f.full else "만차 가능성" if v <= f.full + f.cfg["maybe_full"] else "여유"
    def row(v): return {"예측_주차가능대수": int(v["예측_주차가능대수"]), "정식면_남은대수": int(v["정식면_남은대수"]), "상태": state(v["예측_주차가능대수"])}
    delay = ((now_kst() if now is None else pd.Timestamp(now)) - last) / MIN
    return {"주차장": f.m["name"], **info, "마지막실측시각": last.isoformat(), "지금_주차가능대수": int(free.iloc[-1]), "최대_주차가능대수": f.cap, "정식면_만차기준": f.full,
            "실측지연": bool(delay > STALE_MIN), "모델_학습일": f.m["info"]["학습일"], "일별자료_오래됨": bool(f.F["자료_오래됨"].get(last.normalize(), True)),
            "도착예측": [{"도착시각": t.isoformat(), "남은시간_분": int(v["남은시간_분"]), **row(v)} for t, v in near.iterrows()],
            "72시간예측": [{"시각": t.isoformat(), "몇시간뒤": int(v["몇시간뒤"]), **row(v)} for t, v in far.iterrows()]}


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    a = argparse.ArgumentParser()
    a.add_argument("--lot", type=int, choices=[1, 3]); a.add_argument("--now"); a.add_argument("--offline", action="store_true")
    a = a.parse_args()
    for lot in ([a.lot] if a.lot else LOTS):
        r = forecast(lot, a.now, offline=a.offline)
        _replace(HERE / f"output/forecast_lot{lot}.json", json.dumps(r, ensure_ascii=False, indent=1))
        print(r["주차장"], "/", r["날구분"], "/ 마지막 실측", r["마지막실측시각"], "/ 지금", r["지금_주차가능대수"], "대 / 도착예측", len(r["도착예측"]), "개, 72시간", len(r["72시간예측"]), "개")
