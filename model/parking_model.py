"""여의도한강공원 1·3주차장 예측 계산 (학습과 예측이 함께 쓰는 부분)

- 최종 노트북 여의도한강공원1주차장.ipynb / 여의도한강공원3주차장.ipynb 의 식을 그대로 옮겼다. 노트북이 없어도 돌아간다
- 모델 파일(joblib)에는 숫자·표·scikit-learn 모델만 들어 있고, 계산 방법은 이 파일에 있다
- 안에서는 '주차대수'(= 최대 주차가능대수 − 주차가능대수)로 계산하고, 내보낼 때 주차가능대수로 바꾼다
"""
import numpy as np
import pandas as pd

MIN, HOUR, DAY = pd.Timedelta(minutes=1), pd.Timedelta(hours=1), pd.Timedelta(days=1)

# 주차장별로 다른 값
LOTS = {
    1: {"name": "여의도1주차장", "official": 462, "maybe_full": 15, "hot_feel": 33, "night_line": 150},
    3: {"name": "여의도3주차장", "official": 785, "maybe_full": 35, "hot_feel": None, "night_line": None},
}
KIND_DAYS = {                                                    # 주말 도착예측: 모델별로 모양을 배우는 날
    "평소형": pd.to_datetime(["2026-12-19", "2026-12-20"]),
    "변화형": pd.to_datetime(["2026-12-26", "2026-12-27"]),
}
DROP_FEEL, WET_MM = -10, 5                                       # 변화형 기준: 체감온도 급강하(도), 비·눈(mm)
START_STEPS = 13                                                 # 0~2시(13칸)는 고른 모델만 사용
EPOCH = 100                                                      # 평일: 오늘 기울기를 고치는 횟수
FAR_MIN = 180                                                    # 평일: 이 시간(분) 뒤부터 72시간 식 사용
CORRECT_FROM = 12                                                # 3주차장 평일: 이 시각부터 기울기+절편 보정
PRIOR = 18                                                       # 3주차장 평일: 평소 수준을 섞는 무게 (칸)
DAILY_FROM = 13                                                  # 3주차장 72시간: 이 시간 뒤부터 최신 일별 방식
EVE_FROM, EVE_FROM_AM = 13, 4                                    # 성탄절·신정 전날 배율을 곱하기 시작하는 시간
SIZE_PRIOR = 72                                                  # 1주차장 주말: 1배 쪽으로 당기는 무게 (칸)
RECENT_FROM = 180                                                # 3주차장 일요일: 이 시간(분) 뒤부터 오늘 오차의 평균 사용


# ---------------------------------------------------------------- 공통
def minute_of(idx):
    return idx.hour * 60 + idx.minute


def day_10min(d):
    return pd.date_range(d, periods=144, freq="10min")


def day_type(lot, d):
    """토 / 일 / 공휴일(평일에 낀 날). 3주차장 성탄절은 예배일이라 '일'"""
    if lot == 3 and (d.month, d.day) == (12, 25): return "일"
    return {5: "토", 6: "일"}.get(d.dayofweek, "공휴일")


def shape_kind(lot, d):
    """어느 요일의 모양을 쓸지: 평일에 낀 공휴일은 토요일 모양"""
    k = day_type(lot, d)
    return "토" if k == "공휴일" else k


def predict_level(fitted, F):
    """일별 모델 4개(트리는 난수 3개씩)의 평균 → 하루 평균 주차대수"""
    P = pd.DataFrame({name: np.mean([m.predict(F) for m in ms], axis=0) for name, ms in fitted.items()}, index=F.index)
    return P.mean(axis=1)


# ---------------------------------------------------------------- 날씨 · 일별 변수
def weather_table(wx, seen):
    """Open-Meteo 응답 → 일별 날씨. 관측(seen)과 겹치는 날의 평균 차이만큼 예보를 보정하고, 관측 뒤에 이어 붙인다"""
    hr = pd.DataFrame(wx["hourly"])
    hr.index = pd.to_datetime(hr.pop("time"))
    hr = hr[(hr.index.hour >= 9) & (hr.index.hour <= 18)]
    hr = hr.groupby(hr.index.normalize()).mean()
    dy = pd.DataFrame(wx["daily"])
    dy.index = pd.to_datetime(dy.pop("time"))
    fc = pd.DataFrame({"기온_낮평균": hr["temperature_2m"], "기온_최고": dy["temperature_2m_max"], "강수량": dy["precipitation_sum"],
                       "풍속_낮평균": hr["wind_speed_10m"], "습도_낮평균": hr["relative_humidity_2m"], "운량_낮평균": hr["cloud_cover"] / 10,
                       "일조합": dy["sunshine_duration"] / 3600, "신적설": dy["snowfall_sum"]})
    both = fc.index.intersection(seen.index)
    for c in ("기온_낮평균", "기온_최고", "풍속_낮평균", "습도_낮평균", "운량_낮평균", "일조합"):
        if len(both): fc[c] += (seen.loc[both, c] - fc.loc[both, c]).mean()
    fc["운량_낮평균"], fc["일조합"] = fc["운량_낮평균"].clip(0, 10), fc["일조합"].clip(0, 9)
    return pd.concat([seen[fc.columns], fc[fc.index > seen.index.max()]])


def daily_features(h, wx, holidays):
    """과거 자료 h 와 날씨 예보 wx → 예보가 있는 날까지의 일별 변수"""
    wx_all = weather_table(wx, h["weather"])
    end = h["cars"].index.max()
    idx = h["cars"].index.append(pd.date_range(end + DAY, wx_all.index.max()))
    F = pd.DataFrame(index=idx)
    ang = 2 * np.pi * idx.day_of_year / 365.25
    for j in (1, 2):
        F[f"sin{j}"], F[f"cos{j}"] = np.sin(j * ang), np.cos(j * ang)
    for i, name in enumerate("월화수목금토일"):
        F[f"요일_{name}"] = (idx.dayofweek == i).astype(int)
    hol = (h["holiday"].reindex(idx, fill_value=0) == 1) | idx.isin(holidays)
    F["공휴일"] = hol.astype(int)
    F["행사일"] = idx.isin(h["events"]).astype(int)
    cars = h["cars"].reindex(idx)
    recent = pd.concat([cars.shift(7 * j) for j in range(1, 9)], axis=1).median(axis=1)
    old = recent.isna() & (idx > end)                            # 일별 자료가 8주 넘게 갱신되지 않은 날: 같은 요일의 마지막 값
    F["최근8주_같은요일"] = recent.where(~old, recent.groupby(idx.dayofweek).ffill())
    F["자료_오래됨"] = old
    F = F.join(wx_all)
    F["비온날"] = (F["강수량"] >= 1).astype(int)
    for c in h["season"].columns:                                # 꽃·단풍 기간: 자료가 없는 앞날은 0
        F[c] = h["season"][c].reindex(idx, fill_value=0)
    rest = (hol | (idx.dayofweek >= 5)).astype(int)
    run = (rest.diff() != 0).cumsum()
    F["연휴길이"] = np.where(rest == 1, rest.groupby(run).transform("size"), 0)
    F["연휴_몇째날"] = np.where(rest == 1, rest.groupby(run).cumcount() + 1, 0)
    F["연휴_마지막날"] = ((rest == 1) & (rest.shift(-1, fill_value=0) == 0)).astype(int)
    F["다음날_쉬는날"], F["전날_쉬는날"] = rest.shift(-1, fill_value=0), rest.shift(1, fill_value=0)
    t = F["기온_낮평균"]
    F["쾌적기온"] = np.exp(-(t - 20) ** 2 / (2 * 6 ** 2))
    F["기온_평년차"] = t - t.groupby(idx.dayofyear).transform("mean").rolling(15, center=True, min_periods=1).mean()
    F["전날_강수량"] = F["강수량"].shift(1)
    F["비강도"] = pd.cut(F["강수량"].fillna(0), [-0.1, 0.9, 5, 20, 1e9], labels=False)
    F["비_오후까지"] = ((F["강수량"] >= 5) & (F["일조합"] < 2)).astype(int)
    for c in ("PM10", "PM2.5"):                                  # 앞으로의 미세먼지 = 최근 7일 평균
        F[c] = h["pm"][c].reindex(idx)
        F.loc[idx > h["pm"].index.max(), c] = h["pm"][c].tail(7).mean()
    F["축제있음"] = 0
    for name, spans in h["festivals"].items():
        for s, e in spans:
            on = (idx >= s) & (idx <= e)
            if name == "책읽는한강공원": on &= idx.dayofweek == 5   # 토요일만
            F.loc[on, "축제있음"] = 1
    return F


def hourly_features(F, dates, cols, lot):
    """일별 변수 → 시간별 (하루 24줄) + 시각, 3주차장은 예배일·예배규모"""
    worship = {6: 0.5, 7: 0.5, 8: 1.0, 9: 1.0, 10: 1.0, 11: 1.0, 12: 0.7, 13: 0.7, 14: 0.7, 15: 0.7}
    G = F.loc[dates, cols]
    G = G.loc[G.index.repeat(24)].copy()
    h = np.tile(np.arange(24), len(dates))
    for k in (1, 2, 3):
        G[f"시sin{k}"], G[f"시cos{k}"] = np.sin(2 * np.pi * k * h / 24), np.cos(2 * np.pi * k * h / 24)
    if lot == 3:
        G["예배일"] = [int(day_type(lot, d) == "일") for d in G.index]
        G["예배규모"] = G["예배일"] * np.array([worship.get(x, 0) for x in h])
    G.index = G.index + pd.to_timedelta(h, unit="h")
    return G


def feels_like(w):
    """체감온도 (기상청 식): 10도 이하는 바람, 20도 이상은 습도를 반영"""
    t, h, v = w["기온_낮평균"], w["습도_낮평균"], (w["풍속_낮평균"] * 3.6).clip(lower=4.8) ** 0.16
    cold = np.minimum(13.12 + 0.6215 * t - 11.37 * v + 0.3965 * v * t, t)
    tw = t * np.arctan(0.151977 * (h + 8.313659) ** 0.5) + np.arctan(t + h) - np.arctan(h - 1.67633) + 0.00391838 * h ** 1.5 * np.arctan(0.023101 * h) - 4.686035
    hot = -0.2442 + 0.55399 * tw + 0.45535 * t - 0.0022 * tw ** 2 + 0.00278 * tw * t + 3.0
    return pd.Series(np.where(t <= 10, cold, np.where(t >= 20, hot, t)), index=w.index)


# ---------------------------------------------------------------- 평일: 하루 모양과 직선식
def day_shape(obs, usual_dow):
    """평일 실측 → (하루 모양: 평균 1, 요일별 평소 수준)"""
    M = pd.DataFrame({d: pd.Series(v.to_numpy(), index=minute_of(v.index)) for d, v in obs.groupby(obs.index.normalize())})
    M = M.reindex(range(0, 1440, 10))
    s = M.mean(axis=1).interpolate(limit_direction="both")
    s /= s.mean()
    for _ in range(20):                                          # 일부 시각만 있는 날은 있는 칸끼리 수준을 맞춤
        lev = pd.Series({d: M[d].sum() / s[M[d].notna()].sum() for d in M})
        s = (M / lev).median(axis=1).interpolate(limit_direction="both").rolling(3, center=True, min_periods=1).mean()
        s /= s.mean()
    k = np.median([lev[d] / usual_dow[d.dayofweek] for d in lev.index])
    return s, usual_dow * k


def shape_x(shape, idx):
    return shape[minute_of(idx)].to_numpy()


def line_fit(x, y, epoch=2000, lr=0.5):
    """평소 식 주차대수 = w * x + b 를 경사하강법으로 학습 (x = 하루 모양 값)"""
    w = b = 1.0
    for _ in range(epoch):
        err = y - (w * x + b)
        w, b = w + lr * (x * err).mean(), b + lr * err.mean()
    return float(w), float(b)


def line_today(line, x, y, lr=0.1):
    """평소 기울기에서 출발해 오늘 실측에 맞춤. 마지막 절편은 지금 실제값을 지나게"""
    w = line[0]
    for _ in range(EPOCH):
        b = y.mean() - w * x.mean()
        w += lr * (x * (y - (w * x + b))).mean()
    return w, y[-1] - w * x[-1]


# ---------------------------------------------------------------- 예측
class Forecaster:
    """모델 파일 내용(m) + 날씨 예보(wx) + 공휴일 목록으로 예측한다. 날짜나 예보가 바뀌면 새로 만든다"""

    def __init__(self, m, wx, holidays=()):
        self.m, self.lot = m, m["lot"]
        self.cap, self.full, self.cfg = m["cap"], m["full_line"], LOTS[m["lot"]]
        self.holidays = set(m["holidays"]) | {pd.Timestamp(x) for x in holidays}
        self.F = daily_features(m["history"], wx, self.holidays)
        we = m["weekend"]
        ok = self.F[we["cols"]].notna().all(axis=1) & (self.F.index > m["history"]["cars"].index.max())
        self.level = predict_level(we["level_model"], self.F.loc[ok, we["cols"]])       # 날짜별 예상 총량
        self.feel = feels_like(self.F)

    def is_rest(self, d):
        return d.dayofweek >= 5 or d in self.holidays

    def table(self, p, index):
        """주차대수 → 주차가능대수 표"""
        free = (self.cap - np.clip(np.asarray(p, dtype=float), 0, self.cap)).round().astype(int)
        return pd.DataFrame({"예측_주차가능대수": free, "정식면_남은대수": np.clip(free - self.full, 0, None), "정식면_만차": (free <= self.full).astype(int)}, index=index)

    # ---- 도착예측 (10분 ~ 6시간)
    def arrival(self, obs, now, minutes):
        """obs: 주차대수(10분). now 까지의 실측만 쓴다. 자정을 넘는 도착은 뺀다 → (표, 정보)"""
        obs = obs[obs.index <= now]
        last = obs.index[-1]
        d = last.normalize()
        left = np.array([k for k in minutes if (last + k * MIN).normalize() == d], dtype=int)
        at = pd.DatetimeIndex([last + int(k) * MIN for k in left], name="도착시각")
        info = {"날구분": day_type(self.lot, d) if self.is_rest(d) else "평일"}
        if not len(left): return self.table([], at).assign(남은시간_분=[]), info
        if self.is_rest(d):
            p, more = self._arrival_rest(obs, d, at, left)
            info |= more
        else:
            p = self._arrival_weekday(self.weekday_only(obs), at, left)
        return self.table(p, at).assign(남은시간_분=left), info

    def weekday_only(self, obs):
        return obs[(obs.index.dayofweek < 5) & ~obs.index.normalize().isin(self.holidays)]

    def eve_ratio(self, t, ahead, now):
        """성탄절·신정 전날이면 곱할 배율, 나머지는 1"""
        r = np.array([self.m["weekday"]["eve_ratio"].get((x.month, x.day), 1.0) for x in t])
        morning = np.array([now.hour < 12 and x.date() == now.date() for x in t], dtype=bool)
        ahead = np.asarray(ahead, dtype=float)
        return np.where(morning, 1 + (r - 1) * np.minimum(ahead / EVE_FROM_AM, 1), np.where(ahead >= EVE_FROM, r, 1.0))

    def _floor_activity(self, seen):
        """3주차장 72시간(12시간 이내) 식: 최근 24시간 바닥값 + 활동"""
        shape, usual = self.m["weekday"]["active"]
        floor = seen[seen.index >= seen.index[-1] - 24 * HOUR].min()
        return lambda idx: floor + usual.reindex(idx.dayofweek).to_numpy() * shape_x(shape, idx)

    def _arrival_weekday(self, seen, at, left):
        w = self.m["weekday"]
        last_t, last = seen.index[-1], seen.iloc[-1]
        today = seen[seen.index >= last_t.normalize()]
        x = shape_x(w["shape"], at)
        if self.lot == 1 or last_t.hour >= CORRECT_FROM:
            a, b = line_today(w["line"], shape_x(w["shape"], today.index), today.to_numpy(dtype=float))
            p = a * x + b
        else:                                                    # 3주차장 12시 전: 오늘 총량을 추정
            base = w["usual"][last_t.dayofweek]
            level = (today.sum() + PRIOR * base) / (shape_x(w["shape"], today.index).sum() + PRIOR)
            p = level * x + last - level * w["shape"][minute_of(last_t)]
        p = self.cap - (self.cap - np.clip(p, 0, self.cap)).round()                       # 노트북과 같이 대수로 반올림한 뒤 배율
        far = left >= FAR_MIN
        if self.lot == 1: return p * np.where(far, self.eve_ratio(at, left / 60, last_t), 1.0)
        expect = self._floor_activity(seen)
        q = expect(at) + np.exp(-left / 60 / 12) * (last - expect(pd.DatetimeIndex([last_t]))[0])
        return np.where(far, q * self.eve_ratio(at, left / 60, last_t), p)

    # ---- 주말·공휴일: 평소형 / 변화형
    def pick_kind(self, d, obs):
        """그날 시작할 모델과 이유"""
        first = d - DAY if d.dayofweek == 6 else d
        week = [x for x in pd.date_range(first - 7 * DAY, first - DAY) if x.dayofweek < 5]
        feel = self.feel.get(d, np.nan)
        why = []
        if np.nanmin([feel - self.feel.get(d - 7 * DAY, np.nan), feel - self.feel.reindex(week).mean(), 99]) <= DROP_FEEL: why.append("체감온도 급강하")
        if self.F["강수량"].get(d, 0) >= WET_MM: why.append("비·눈")
        if self.cfg["hot_feel"] and feel >= self.cfg["hot_feel"]: why.append("더위")
        if self.lot == 3:
            near = [first - DAY, first + 2 * DAY] if d.dayofweek >= 5 else [d]
            if any(x in self.holidays for x in near): why.append("연휴")
        kind = "변화형" if why else "평소형"
        if self.cfg["night_line"]:                               # 1주차장: 전날 23시대 주차대수로 최종 결정
            v = obs[(obs.index >= d - HOUR) & (obs.index < d)]
            if len(v): kind, why = ("평소형" if v.iloc[-1] >= self.cfg["night_line"] else "변화형"), [f"전날 밤 {v.iloc[-1]:.0f}대"]
        return kind, ", ".join(why) or "해당 없음"

    def _arrival_rest(self, obs, d, at, left):
        shapes, k = self.m["weekend"]["kind_shape"], shape_kind(self.lot, d)
        usual, change = (pd.Series(shapes[n, k] * self.level[d], index=day_10min(d)) for n in ("평소형", "변화형"))
        seen = obs[obs.index >= d]
        last_t, last = seen.index[-1], seen.iloc[-1]
        kind, why = self.pick_kind(d, obs)

        def gap(act):                                            # 오늘 실측과 모양이 얼마나 다른지 (높낮이 차이는 뺌)
            e = seen - act[seen.index]
            return ((e - e.mean()) ** 2).mean() + 1
        w = float(kind == "변화형") if len(seen) < START_STEPS else gap(usual) / (gap(usual) + gap(change))
        act = (1 - w) * usual + w * change
        if self.lot == 1:                                        # 지금 값 + 크기 × 활동의 변화
            x, y = act[seen.index] - act[seen.index].mean(), seen - seen.mean()
            prior = SIZE_PRIOR * act.std(ddof=0) ** 2
            size = np.clip(((x * y).sum() + prior) / ((x ** 2).sum() + prior), 0.3, 2.0)
            p = last + size * (act[at].to_numpy() - act[last_t])
        else:                                                    # 활동 + 오차 (일요일 3시간 뒤부터는 오늘 오차의 평균)
            err = seen - act[seen.index]
            add = np.full(len(left), err.iloc[-1])
            if day_type(3, d) == "일":
                age = np.exp(-np.asarray((last_t - seen.index) / MIN, dtype=float) / 60)
                add[left >= RECENT_FROM] = (err * age).sum() / age.sum()
            p = act[at].to_numpy() + add
        return p, {"시작모델": kind, "이유": why, "변화형비중": round(float(w), 2)}

    # ---- 72시간 (매 정각)
    def hours72(self, obs, now, hours=72):
        """now 의 다음 정각부터 hours 시간. 평일과 주말·공휴일을 각자의 모델로 예측해 합친다"""
        obs = obs[obs.index <= now]
        t = pd.date_range(now.floor("h") + HOUR, periods=hours, freq="h")
        rest = np.array([self.is_rest(x.normalize()) for x in t])
        out = pd.Series(np.nan, index=t)
        if (~rest).any(): out[~rest] = self._weekday72(self.weekday_only(obs), now, t[~rest])
        for d in sorted({x.normalize() for x in t[rest]}):
            if d not in self.level.index: continue               # 날씨 예보가 없는 날
            act = self._activity_hour(d)
            q = act.index[(act.index > now) & (act.index <= t[-1])]
            floor = obs[obs.index >= now - 24 * HOUR].min()
            p = act[q] + floor
            if d == now.normalize(): p += obs.iloc[-1] - (act[now.floor("h")] + floor)
            out[q] = p.clip(0, self.cap)
        out = out.dropna()
        ahead = np.ceil(np.asarray((out.index - now) / HOUR, dtype=float)).astype(int)
        return self.table(out, out.index.rename("시각")).assign(몇시간뒤=ahead)

    def _weekday72(self, seen, now, t):
        w = self.m["weekday"]
        last_t, last = seen.index[-1], seen.iloc[-1]
        ahead = np.ceil(np.asarray((t - now) / HOUR, dtype=float)).astype(int)
        if self.lot == 1:
            today = seen[seen.index >= last_t.normalize()]
            a, b = line_today(w["line"], shape_x(w["shape"], today.index), today.to_numpy(dtype=float))
            return np.clip((a * shape_x(w["shape"], t) + b) * self.eve_ratio(t, ahead, now), 0, self.cap)
        passed = np.asarray((t - last_t) / HOUR, dtype=float)
        keep = np.exp(-passed / np.where(t.normalize() == last_t.normalize(), 12, 24))
        at_last = pd.DatetimeIndex([last_t])
        expect = self._floor_activity(seen)
        p = self.cap - (self.cap - np.clip(expect(t) + keep * (last - expect(at_last)[0]), 0, self.cap)).round()
        shape, usual = w["daily"]                                # 13시간 뒤부터: 최신 일별 자료의 요일 수준 × 하루 모양
        base = lambda idx: usual.reindex(idx.dayofweek).to_numpy() * shape_x(shape, idx)
        q = base(t) + keep * (last - base(at_last)[0])
        return np.clip(np.where(ahead >= DAILY_FROM, q, p) * self.eve_ratio(t, ahead, now), 0, self.cap)

    def _activity_hour(self, d):
        we, kind = self.m["weekend"], day_type(self.lot, d)
        idx = pd.date_range(d, periods=24, freq="h")
        if self.lot == 1: return pd.Series(we["hour_shape"][shape_kind(1, d)] * self.level[d], index=idx).clip(lower=0)
        model, use = we["hour_model"][kind]
        a = pd.Series(model.predict(hourly_features(self.F, [d], we["cols"], 3)[use]), index=idx).clip(lower=0)
        return a * (we["saturday_trust"] if kind == "토" else 1.0)
