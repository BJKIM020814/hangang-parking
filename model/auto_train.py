"""매일 재학습: 어제까지의 자료로 두 주차장의 평일·주말 모델을 다시 만들어 models/ 를 바꾼다 (GitHub Actions retrain.yml 이 실행)

  python auto_train.py            오늘 아직 성공하지 못한 주차장만
  python auto_train.py --force    오늘 이미 성공했어도 다시

- 새 모델이 점검을 통과할 때만 바꾼다. 실패하면 쓰던 모델이 그대로 남는다
- models/meta.json 에 주차장별로 언제, 언제까지의 자료로 배웠는지 적는다
- 기록: auto_train.log
"""
import argparse, json, os, sys, traceback, warnings
from pathlib import Path

warnings.filterwarnings("ignore")
import joblib
import numpy as np
import pandas as pd

from collect_daily import collect
from forecast import DATA, HERE, LIVE, LOTS, _replace, load_holidays, load_weather, now_kst, read_observed
from parking_model import DAY, Forecaster
from train import long_weather, save_model, train

LOG, META = HERE / "auto_train.log", HERE / "models/meta.json"


def say(*a):
    text = " ".join([f"{now_kst():%Y-%m-%d %H:%M:%S}", *map(str, a)])
    key = os.environ.get("SEOUL_API_KEY", "").strip()
    if key: text = text.replace(key, "***")
    print(text, flush=True)
    for f in (LOG, os.environ.get("GITHUB_STEP_SUMMARY")):
        if f:
            with open(f, "a", encoding="utf-8", newline="\n") as o: o.write(text + ("\n" if f == LOG else "\n\n"))


def observed(lot):
    """전체 실측: 저장소 data/ 의 모든 날짜 + 그 전(2026-12-16~21)은 train_data 의 초기 자료"""
    files = sorted(Path(LIVE).glob("????-??-??.csv"))
    if not files: raise ValueError(f"실측 파일이 없습니다: {LIVE}")
    df = pd.concat([pd.read_csv(f, encoding="utf-8-sig") for f in files])
    x = df[df["주차장명"] == LOTS[lot]["name"]]
    s = pd.Series(x["주차가능대수"].to_numpy(dtype=float), index=pd.to_datetime(x["수집시각"]).dt.floor("10min")).dropna()
    return s[~s.index.duplicated()].combine_first(read_observed(DATA, lot)).sort_index()


def check(m, free, wx, today):
    """새 모델로 오늘 0시, 다가오는 토·일을 예측해 본다. 이상하면 오류를 내서 쓰던 모델을 지킨다"""
    f = Forecaster(m, wx, load_holidays())
    cars = (m["cap"] - free).clip(lower=0)
    cars = cars[cars.index < today + DAY]
    if m["info"]["평일_마지막날"] < str((cars.index[cars.index < today].max() - 7 * DAY).date()): raise ValueError("평일 실측이 너무 오래됐습니다")
    now = cars.index[-1]
    far = f.hours72(cars, now)["예측_주차가능대수"]
    if len(far) != 72 or not far.between(0, m["cap"]).all(): raise ValueError(f"72시간 예측이 이상합니다 ({len(far)}칸)")
    for d in [today] + [x for x in pd.date_range(today, today + 6 * DAY) if x.dayofweek >= 5 and x in f.level.index]:
        fake = cars[cars.index < today]
        if f.is_rest(d) and d > today: fake = pd.concat([fake, pd.Series([fake.iloc[-1]], index=[d])])
        elif cars.index[-1] >= d: fake = cars[cars.index <= d + 6 * pd.Timedelta(minutes=10)]
        near = f.arrival(fake, fake.index[-1], range(10, 361, 10))[0]["예측_주차가능대수"]
        if fake.index[-1] >= d and (len(near) == 0 or not near.between(0, m["cap"]).all()): raise ValueError(f"{d:%m-%d} 도착예측이 이상합니다")
    if not all(np.isfinite(v).all() for v in m["weekend"]["kind_shape"].values()): raise ValueError("주말 모양에 빈 값이 있습니다")


def swap(lot, m):
    """새 모델을 다른 이름으로 저장하고 다시 열어 본 뒤에 쓰던 모델과 바꾼다"""
    path = HERE / f"models/parking_lot{lot}.joblib"
    path.parent.mkdir(parents=True, exist_ok=True)
    new = path.with_name(f"new_lot{lot}.joblib")
    save_model(m, new)
    joblib.load(new)
    os.replace(new, path)


def main(force=False):
    today, failed, changed = now_kst().normalize(), 0, 0
    meta = json.loads(META.read_text(encoding="utf-8")) if META.exists() else {}
    todo = [lot for lot in LOTS if force or meta.get(str(lot), {}).get("재학습한_날") != f"{today:%Y-%m-%d}"]
    if not todo:
        say("오늘은 이미 재학습했습니다")
        return 0, 0
    say(f"재학습 시작: {today - DAY:%Y-%m-%d} 까지, 주차장 {todo}")
    try: say("일별 이용 현황:", collect())
    except Exception as e: say("일별 이용 현황을 받지 못해 있는 자료로 학습합니다:", e)
    wx = load_weather()
    wx_long = long_weather(wx)
    for lot in todo:
        name = LOTS[lot]["name"]
        try:
            free = observed(lot)
            n = int(((free.index >= today - DAY) & (free.index < today)).sum())
            m = train(lot, DATA, wx, today, free, wx_long)
            m["info"]["학습자료_마지막날"] = f"{today - DAY:%Y-%m-%d}"
            check(m, free, wx, today)
            swap(lot, m)
            i = m["info"]
            meta[str(lot)] = {"재학습한_날": f"{today:%Y-%m-%d}", **i}
            _replace(META, json.dumps(meta, ensure_ascii=False, indent=1))
            changed += 1
            say(f"{name} 완료: 어제 실측 {n}/144칸, 평일 {i['평일_일수']}일(~{i['평일_마지막날']}), 주말 총량 ~{i['주말총량_마지막날']}, 평소형 {i['주말모양_평소형']}, 변화형 {i['주말모양_변화형']}")
        except Exception:
            failed += 1
            say(f"{name} 실패, 쓰던 모델을 그대로 씁니다\n{traceback.format_exc()}")
    return failed, changed


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    a = argparse.ArgumentParser(); a.add_argument("--force", action="store_true")
    try: failed, changed = main(a.parse_args().force)
    except Exception:
        say("실패, 쓰던 모델을 그대로 씁니다\n" + traceback.format_exc())
        failed, changed = 1, 0
    if os.environ.get("GITHUB_OUTPUT"):
        with open(os.environ["GITHUB_OUTPUT"], "a") as o: o.write(f"changed={changed}\n")
    sys.exit(1 if failed else 0)
