"""1·3주차장 최종 모델을 학습해 models/parking_lot1.joblib, parking_lot3.joblib 로 저장한다

  python train.py                       두 주차장 모두 (자료 폴더 기본값: train_data)
  python train.py --lot 1 --data 경로    한 주차장만 / 자료 폴더 지정

평일·주말 모델 모두 어제까지의 자료로 배운다. 하루에 한 번, 0시가 지난 뒤 다시 학습한다 (자동 실행: auto_train.py)
"""
import argparse, json, os, sys, urllib.request, warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from forecast import DATA, HERE, WX_URL, load_holidays, load_weather, now_kst, read_observed
from parking_model import DAY, KIND_DAYS, LOTS, day_10min, day_shape, day_type, daily_features, hourly_features, line_fit, minute_of, predict_level, shape_x, weather_table

CAL = pd.date_range("2023-01-01", "2026-12-15")                  # 일별 이용 현황(구분·비고 정리본)의 기간. 그 뒤는 일별 API 자료를 이어 쓴다
EVENTS = pd.to_datetime(["2023-06-17", "2023-10-07", "2024-10-05", "2025-09-27", "2026-09-05"])   # 주차장 통제일
WEA = ["기온_낮평균", "기온_최고", "강수량", "비온날", "풍속_낮평균", "습도_낮평균", "운량_낮평균", "일조합", "신적설"]
FULL_DAY = 130                                                   # 하루 144칸 중 이만큼 있어야 주말 모양으로 배운다
SEA = ["벚꽃기간", "봄꽃기간", "아까시기간", "단풍기간", "벚꽃가까움"]
FESTIVALS = {                                                    # 3주차장만 사용
    "봄꽃축제": [("2023-04-04", "2023-04-09"), ("2024-03-29", "2024-04-02"), ("2025-04-08", "2025-04-12"), ("2026-04-03", "2026-04-07")],
    "한강페스티벌여름": [("2023-08-04", "2023-08-20"), ("2024-07-26", "2024-08-11"), ("2025-07-26", "2025-08-24"), ("2026-07-25", "2026-08-23")],
    "책읽는한강공원": [("2023-04-08", "2023-05-27"), ("2023-09-09", "2023-10-28"), ("2024-04-13", "2024-05-25"), ("2024-09-07", "2024-10-26"),
                ("2025-04-12", "2025-05-24"), ("2025-09-06", "2025-10-25"), ("2026-04-11", "2026-05-23"), ("2026-09-12", "2026-10-31")],
    "종이비행기축제": [("2024-09-28", "2024-09-28"), ("2026-10-10", "2026-10-10")],
    "눈썰매장": [("2023-12-22", "2024-02-12"), ("2024-12-20", "2025-02-16"), ("2025-12-31", "2026-02-18")],
}
HOLIDAY_COLS = ["연휴길이", "연휴_몇째날", "연휴_마지막날", "다음날_쉬는날", "전날_쉬는날"]
WEATHER_COLS = ["쾌적기온", "기온_평년차", "전날_강수량", "비강도", "비_오후까지"]
BASE = ["sin1", "cos1", "sin2", "cos2", *[f"요일_{d}" for d in "월화수목금토일"], "공휴일", "행사일", "최근8주_같은요일", *WEA, *SEA]
WEEKEND_COLS = {1: BASE + HOLIDAY_COLS + WEATHER_COLS + ["PM10"],                                    # 관계가 약한 열은 뺀 뒤
                3: BASE + ["축제있음"] + WEATHER_COLS + HOLIDAY_COLS + ["PM10", "PM2.5"]}
WEEKEND_DROP = {1: ["아까시기간", "단풍기간"], 3: ["아까시기간", "단풍기간", "전날_강수량"]}
DAILY_MODELS = {
    "Ridge": (lambda s: make_pipeline(StandardScaler(), Ridge(alpha=1.0)), [0]),
    "RandomForest": (lambda s: RandomForestRegressor(300, min_samples_leaf=2, random_state=s, n_jobs=-1), [0, 1, 2]),
    "ExtraTrees": (lambda s: ExtraTreesRegressor(300, min_samples_leaf=2, random_state=s, n_jobs=-1), [0, 1, 2]),
    "GradientBoosting": (lambda s: GradientBoostingRegressor(n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.9, random_state=s), [0, 1, 2]),
}
wrong = lambda d: d["비고"].fillna("").str.contains("집계오류|침수")


def season_table(ssn):
    """계절관측 → 날짜별 벚꽃·봄꽃·아까시·단풍 기간"""
    def at(code, phase, year):
        r = ssn.loc[(ssn["계절관측코드"] == code) & (ssn["계절현상코드"] == phase) & (ssn["관측년도"] == year), "관측일"]
        return r.iloc[0] if len(r) else None
    S, bloom = pd.DataFrame(0, index=CAL, columns=SEA[:4]), {}
    for yr in range(2023, 2027):
        b, f = at("503", "501", yr) or at("205", "202", yr), at("503", "504", yr) or at("205", "203", yr)   # 윤중로 벚꽃 개화·만개 (없으면 서울)
        bloom[yr] = b
        S.loc[b:f + 7 * DAY, "벚꽃기간"] = 1
        S.loc[at("203", "202", yr):f + 7 * DAY, "봄꽃기간"] = 1
        S.loc[at("206", "202", yr):at("206", "203", yr) + 7 * DAY, "아까시기간"] = 1
        S.loc[at("302", "301", yr):at("302", "302", yr) + 7 * DAY, "단풍기간"] = 1
    k = (CAL - pd.DatetimeIndex(pd.Series(CAL.year, index=CAL).map(bloom))).days
    S["벚꽃가까움"] = np.exp(-(k - 5) ** 2 / (2 * 7 ** 2))
    return S


def usual_level(r):
    """최근 8주 평일 r → 요일별 하루 평균 주차대수 (같은 요일 중앙값에서 크게 벗어난 날은 제외)"""
    bad = wrong(r)
    for c in ("주차대수", "이용시간"):
        med = r.groupby(r.index.dayofweek)[c].transform("median")
        dev = (r[c] - med).abs()
        mad = dev.groupby(r.index.dayofweek).transform("median") * 1.4826
        bad |= dev > 2.5 * mad.clip(lower=0.05 * med)
    r = r[~bad]
    return r["이용시간"].groupby(r.index.dayofweek).mean() / 1440


def train_weekday(lot, past, day, api, holidays):
    """past: 어제까지의 평일 주차대수(10분)"""
    wd = day[day["구분"] == "평일"]
    usual_dow = usual_level(wd[wd.index > day.index.max() - pd.Timedelta(weeks=8)])
    shape, usual = day_shape(past, usual_dow)
    lev = (wd["이용시간"] / 1440)[~wrong(wd)].asfreq("D")
    ratio = (lev / pd.concat([lev.shift(7 * k) for k in range(1, 9)], axis=1).median(axis=1)).dropna()
    m = {"shape": shape, "usual": usual, "line": line_fit(shape_x(shape, past.index), past.to_numpy(dtype=float)),
         "eve_ratio": {(a, b): float(ratio[(ratio.index.month == a) & (ratio.index.day == b)].mean()) for a, b in [(12, 24), (12, 31)]}}
    if lot == 1: return m
    # 3주차장: 바닥값을 뺀 활동 (3시간 이상 뒤 도착, 72시간의 12시간 이내)
    active = past - past.groupby(past.index.normalize()).transform("min")
    s2, _ = day_shape(active, usual_dow)
    end = active[active.index.normalize() == active.index.max().normalize()]
    m["active"] = (s2, usual_dow * (end.sum() / s2[minute_of(end.index)].sum() / usual_dow[end.index[0].dayofweek]))
    # 3주차장: 최신 일별 자료의 요일 수준 (72시간의 13시간 뒤부터)
    new = api[(api.index > day.index.max()) & (api.index.dayofweek < 5) & ~api.index.isin(holidays)]
    daily = pd.concat([wd[["주차대수", "이용시간", "비고"]], new]).sort_index()
    last = past.index.max().normalize()
    real = pd.Series({d: v.sum() / shape[minute_of(v.index)].sum() for d, v in past.groupby(past.index.normalize())})
    k = (real / (daily.loc[:last, "이용시간"] / 1440).reindex(real.index)).median()
    m["daily"] = (shape, usual_level(daily[(daily.index <= last) & (daily.index > last - pd.Timedelta(weeks=8))]) * k)
    return m


def kind_days(lot, z, shape10, today, hat, holidays):
    """평소형·변화형이 배울 날. 새 토·일은 실측 모양이 더 가까운 쪽에 넣는다 (평일에 낀 공휴일과 성탄절은 넣지 않음)"""
    days = {n: [d for d in v if d < today and d in hat.index] for n, v in KIND_DAYS.items()}
    base = {(n, day_type(lot, d)): shape10(d) for n, v in days.items() for d in v}
    count = z.groupby(z.index.normalize()).size()
    for d in count.index[count >= FULL_DAY]:
        k = day_type(lot, d)
        if d <= max(KIND_DAYS["변화형"]) or d >= today or d.dayofweek < 5 or d in holidays or d not in hat.index: continue
        def gap(n):
            x, y = base[n, k] - base[n, k].mean(), shape10(d) - shape10(d).mean()
            return ((y - np.clip((x * y).sum() / (x ** 2).sum(), 0.3, 2.0) * x) ** 2).mean()      # 크기 차이는 맞춘 뒤 모양만 비교
        days[min(KIND_DAYS, key=gap)].append(d)
    return days


def train_weekend(lot, z, day, total, F, hist, cap, today, holidays):
    """z: 전체 주차대수(10분), total: 일별 이용시간, F: 일별 변수"""
    CAL = hist["cars"].index                                     # 2023-01-01 ~ 일별 자료의 마지막 날
    free_open = day["비고"].eq("명절 무료개방").reindex(CAL, fill_value=False)
    rest = (CAL.dayofweek >= 5) | (hist["holiday"] == 1)
    need = WEEKEND_COLS[lot]
    if lot == 1: need = need + ["PM2.5"]
    T = F.loc[CAL[rest], need].assign(주차대수=hist["cars"]).dropna()             # 빈 값이 있는 날은 뺀다
    cols = [c for c in WEEKEND_COLS[lot] if c not in WEEKEND_DROP[lot] + ["행사일"] and T[c].nunique() > 1] + ["행사일"]
    level = (total / 1440).reindex(T.index).dropna()
    # 명절 무료개방 중 앞뒤 4주 평소 주말의 0.5배 미만이거나 2배 넘는 날은 뺀다
    opened = free_open.reindex(level.index)
    normal = level[~opened & ~level.index.isin(EVENTS)]
    def vs_usual(d):
        near = normal[abs((normal.index - d).days) <= 28]
        if d.dayofweek >= 5: near = near[near.index.dayofweek == d.dayofweek]
        return level[d] / near.median()
    level = level.drop([d for d in level.index[opened] if not 0.5 <= vs_usual(d) <= 2])
    fitted = {n: [mk(s).fit(F.loc[level.index, cols], level) for s in seeds] for n, (mk, seeds) in DAILY_MODELS.items()}
    ok = F.index[F[cols].notna().all(axis=1) & (F.index > day.index.max())]
    hat = predict_level(fitted, F.loc[ok, cols])                 # 실측 주말의 총량 예측 (모양을 나눌 기준)
    for n in ("RandomForest", "ExtraTrees"):
        for x in fitted[n]: x.n_jobs = 1                         # 서버에서 예측할 때 CPU 를 모두 쓰지 않게

    def shape10(x):
        v = z.reindex(day_10min(x)).interpolate(limit_direction="both").rolling(3, center=True, min_periods=1).mean()
        return (v - v.min()).to_numpy() / hat[x]
    kinds = kind_days(lot, z, shape10, today, hat, holidays)
    w = {"cols": cols, "level_model": fitted, "trained_days": len(level), "level_until": level.index.max(), "kind_days": kinds,
         "kind_shape": {(n, k): np.median([shape10(x) for x in days if day_type(lot, x) == k], axis=0) for n, days in kinds.items() for k in ("토", "일")}}
    # 72시간: 실측 주말의 시간별 모양
    zh = z[z.index.minute == 0]
    real = [d for d in zh.index.normalize().unique() if (d.dayofweek >= 5 or d in holidays) and (zh.index.normalize() == d).sum() >= 20 and d < today and d in hat.index]
    def shape24(d):
        v = zh[zh.index.normalize() == d]
        v = v.set_axis(v.index.hour).reindex(range(24)).interpolate(limit_direction="both")
        return (v - v.min()) / hat[d]
    pick = lambda k: pd.concat([shape24(d) for d in real if day_type(lot, d) == k and not (lot == 3 and (d.month, d.day) == (12, 25))], axis=1).median(axis=1).to_numpy()
    w["real_days"], w["hour_shape"] = real, {k: pick(k) for k in ("토", "일")}
    if lot == 1: return w
    # 3주차장: 과거 주말을 모양 × 총량으로 되살려 시간대 모델 학습
    w["hour_model"] = {}
    for kind in ("토", "일", "공휴일"):
        past = [d for d in level.index if kind == "공휴일" or day_type(3, d) == kind]
        y = np.concatenate([np.clip(w["hour_shape"]["일" if day_type(3, d) == "일" else "토"] * level[d], 0, cap) for d in past])
        G = hourly_features(F, past, cols, 3)
        use = [c for c in G.columns if G[c].nunique() > 1]
        w["hour_model"][kind] = (HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, random_state=0).fit(G[use], y), use)
    n = sum(day_type(3, d) == "토" for d in real)
    w["saturday_trust"] = n / (n + 1)                            # 배운 토요일이 적으면 활동을 덜 믿기
    return w


def long_weather(wx):
    """지난 92일이 들어 있는 예보. 관측 파일(csv) 뒤의 지난 날씨를 채우는 데 쓴다. 못 받으면 서비스용 예보(14일)를 쓴다"""
    try: return json.loads(urllib.request.urlopen(WX_URL.replace("past_days=14", "past_days=92"), timeout=30).read().decode("utf-8"))
    except Exception as e:
        print("지난 날씨를 받지 못해 최근 14일만 씁니다:", e, file=sys.stderr)
        return wx


def train(lot, data, wx, today=None, free=None, wx_long=None):
    """today 의 전날까지로 학습한다. free: 주차가능대수(10분)를 직접 넘길 때. wx_long: 지난 날씨를 채울 예보"""
    data, name = Path(data), LOTS[lot]["name"]
    read = lambda f, **k: pd.read_csv(data / f, encoding="utf-8-sig", **k)
    day = pd.concat([read("여의도_1_3주차장_주말_공휴일_20230101_20261215.csv"), read("여의도_1_3주차장_평일_20230101_20261215.csv")])
    day["날짜"] = pd.to_datetime(day["날짜"])
    day = day[day["주차장명"] == name].set_index("날짜").sort_index()
    api = read("여의도_1_3주차장_일별_API.csv", parse_dates=["날짜"])
    api = api[api["주차장명"] == name].set_index("날짜")[["주차대수", "이용시간"]]
    weather = read("기상청_서울108_일별날씨_2023_2026.csv", parse_dates=["날짜"]).set_index("날짜")
    ssn = read("기상청_서울108_계절관측_2023_2026.csv", parse_dates=["관측일"], dtype={"계절관측코드": str, "계절현상코드": str})
    pm = read("서울대기_영등포구_일별미세먼지_2023_2026.csv", parse_dates=["날짜"]).set_index("날짜")
    free = read_observed(data, lot) if free is None else free
    today = pd.Timestamp(today or now_kst()).normalize()
    free, api = free[free.index < today], api[api.index < today]                          # 어제까지만 배운다
    cap = int(free.max())                                        # 어제까지 관측된 최대 주차가능대수
    z = cap - free
    holidays = set(day.index[day["구분"] == "공휴일"]) | load_holidays()
    new = api[api.index > CAL.max()]                             # 정리본 뒤의 일별 자료 (이틀쯤 늦게 올라온다)
    cal = pd.date_range(CAL[0], max(CAL.max(), new.index.max()))
    seen = weather.loc[weather.index < today, [c for c in WEA if c != "비온날"]]
    past_wx = weather_table(wx_long or wx, seen)                 # 관측 파일이 끝난 뒤 어제까지의 날씨
    hist = {"cars": pd.concat([day["주차대수"].where(~wrong(day)), new["주차대수"]]).reindex(cal),
            "holiday": ((day["구분"] == "공휴일").reindex(cal, fill_value=False) | cal.isin(holidays)).astype(int),
            "season": season_table(ssn), "weather": past_wx[past_wx.index < today], "pm": pm[["PM10", "PM2.5"]], "events": EVENTS, "festivals": FESTIVALS if lot == 3 else {}}
    F = daily_features(hist, wx, holidays)
    past = z[(z.index < today) & (z.index.dayofweek < 5) & ~z.index.normalize().isin(holidays)]
    m = {"lot": lot, "name": name, "cap": cap, "full_line": cap - LOTS[lot]["official"], "holidays": sorted(holidays), "history": hist,
            "weekday": train_weekday(lot, past, day, api, holidays), "weekend": train_weekend(lot, z, day, pd.concat([day["이용시간"], new["이용시간"]]), F, hist, cap, today, holidays),
            "info": {"학습일": str(pd.Timestamp.now().floor("s")), "평일_마지막날": str(past.index.max().date()), "평일_일수": int(past.index.normalize().nunique()),
                     "python": sys.version.split()[0], "scikit-learn": sklearn.__version__, "pandas": pd.__version__, "numpy": np.__version__}}
    w, day_list = m["weekend"], lambda v: [str(d.date()) for d in v]
    m["info"] |= {"주말총량_마지막날": str(w["level_until"].date()), **{f"주말모양_{n}": day_list(v) for n, v in w["kind_days"].items()}, "주말72시간_모양": day_list(w["real_days"])}
    return m


def save_model(m, path):
    joblib.dump(m, path.with_suffix(".tmp"), compress=3)
    os.replace(path.with_suffix(".tmp"), path)                   # 서비스가 읽는 도중 반쯤 쓴 파일을 보지 않게


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    sys.stdout.reconfigure(encoding="utf-8")
    a = argparse.ArgumentParser()
    a.add_argument("--lot", type=int, choices=[1, 3]); a.add_argument("--data", default=str(DATA)); a.add_argument("--today", help="이 날짜의 전날까지로 학습 (기본값: 오늘)"); a.add_argument("--offline", action="store_true")
    a = a.parse_args()
    wx = load_weather(a.offline)
    wx_long = wx if a.offline else long_weather(wx)
    (HERE / "models").mkdir(exist_ok=True)
    for lot in ([a.lot] if a.lot else LOTS):
        m = train(lot, a.data, wx, a.today, wx_long=wx_long)
        out = HERE / f"models/parking_lot{lot}.joblib"
        save_model(m, out)
        print(f"{m['name']} 저장: {out.name} {out.stat().st_size / 1e6:.1f}MB /", json.dumps(m["info"], ensure_ascii=False))
