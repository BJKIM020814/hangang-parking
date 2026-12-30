"""학습한 모델을 GitHub Release 의 파일 하나(parking_models.zip)로 보관하고 받아 온다. 표준 라이브러리만 쓴다

  python release.py need        오늘 재학습이 필요한지 (GITHUB_OUTPUT 에 need=true/false)
  python release.py download    모델을 models/ 에 받기. 아직 없으면 그냥 끝난다
  python release.py upload      models/ 의 모델로 덮어쓰기
  python release.py nudge       오늘 재학습이 아직이면 retrain.yml 을 시작시킨다 (GitHub 예약이 빠졌을 때 대비)

덮어쓸 때는 새 파일을 다른 이름으로 먼저 올리고, 옛 파일을 지운 뒤 이름을 바꾼다. 중간에 끊겨도 모델이 사라지지 않는다
"""
import hashlib, io, json, os, sys, time, urllib.error, urllib.parse, urllib.request, zipfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
TAG, NAME, NEW = "parking-models", "parking_models.zip", "parking_models_new.zip"
FILES = {"parking_lot1.joblib": "models", "parking_lot3.joblib": "models", "meta.json": "models", "weather.json": "cache"}
KST = timezone(timedelta(hours=9))
START, TRIES, GAP = (0, 10), 5, 60                               # nudge: 0시 10분부터, 하루 5번까지, 60분 간격


def api(method, path, body=None, kind="application/json", accept="application/vnd.github+json"):
    url = path if path.startswith("https://") else f"{os.environ.get('GITHUB_API_URL', 'https://api.github.com')}/repos/{os.environ['GITHUB_REPOSITORY']}{path}"
    data = json.dumps(body).encode() if isinstance(body, dict) else body
    for i in range(4):
        q = urllib.request.Request(url, data=data, method=method, headers={"Accept": accept, "Content-Type": kind, "User-Agent": "parking-forecast"})
        q.add_unredirected_header("Authorization", f"Bearer {os.environ['GITHUB_TOKEN']}")   # 파일 저장소로 넘어갈 때는 토큰을 보내지 않는다
        try:
            with urllib.request.urlopen(q, timeout=120) as a: raw = a.read()
            return raw if accept.endswith("octet-stream") else json.loads(raw or b"null")
        except urllib.error.HTTPError as e:
            if e.code < 500 or i == 3: raise
        except OSError:
            if i == 3: raise
        time.sleep(3 * (i + 1))


def find():
    """(release, {이름: 파일}). 아직 없으면 (None, {}). 접속 오류는 '없음'으로 보지 않고 그대로 오류를 낸다"""
    try: r = api("GET", f"/releases/tags/{TAG}")
    except urllib.error.HTTPError as e:
        if e.code == 404: return None, {}
        raise
    return r, {a["name"]: a for a in r["assets"] if a["state"] == "uploaded"}


def current(assets): return assets.get(NAME) or assets.get(NEW)


def needed(assets):
    """오늘 두 주차장 모두 재학습했는지는 파일 설명(label)에 적힌 날짜로 안다"""
    a, today = current(assets), f"{datetime.now(KST):%Y-%m-%d}"
    return not a or (a.get("label") or "").count(f"={today}") < 2


def download():
    a = current(find()[1])
    if not a: return print("Release 에 모델이 아직 없습니다")
    raw = api("GET", f"/releases/assets/{a['id']}", accept="application/octet-stream")
    if a.get("digest") and a["digest"] != "sha256:" + hashlib.sha256(raw).hexdigest(): raise SystemExit("받은 모델 파일이 깨졌습니다")
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        for f in z.namelist():
            if f not in FILES: continue
            p = HERE / FILES[f] / f
            p.parent.mkdir(exist_ok=True); p.write_bytes(z.read(f))
            if f == "weather.json": os.utime(p, (0, 0))          # 새 예보를 못 받을 때만 쓰게 오래된 파일로 표시
    print("모델을 받았습니다:", a.get("label"))


def upload():
    box = io.BytesIO()
    with zipfile.ZipFile(box, "w", zipfile.ZIP_STORED) as z:
        for f, d in FILES.items():
            if (HERE / d / f).exists(): z.write(HERE / d / f, f)
    raw, meta = box.getvalue(), json.loads((HERE / "models/meta.json").read_text(encoding="utf-8"))
    label = " ".join(f"lot{k}={v['재학습한_날']}" for k, v in sorted(meta.items()))
    r, assets = find()
    if r is None:
        r = api("POST", "/releases", {"tag_name": TAG, "name": "주차 예측 모델 (자동 갱신)", "prerelease": True, "body": "매일 재학습한 모델입니다. 파일 하나를 덮어씁니다."})
    if NEW in assets:                                            # 지난번에 중간에 끊긴 흔적
        if NAME in assets: api("DELETE", f"/releases/assets/{assets[NEW]['id']}")
        else: assets[NAME] = api("PATCH", f"/releases/assets/{assets[NEW]['id']}", {"name": NAME})
    q = urllib.parse.urlencode({"name": NEW, "label": label})
    a = api("POST", r["upload_url"].split("{")[0] + "?" + q, raw, "application/zip")
    if a["size"] != len(raw): raise SystemExit("올린 파일 크기가 다릅니다. 쓰던 모델을 그대로 둡니다")
    if NAME in assets: api("DELETE", f"/releases/assets/{assets[NAME]['id']}")
    api("PATCH", f"/releases/assets/{a['id']}", {"name": NAME, "label": label})
    print(f"모델을 올렸습니다: {len(raw) / 1e6:.1f}MB, {label}")


def nudge():
    now = datetime.now(KST)
    if (now.hour, now.minute) < START or not needed(find()[1]): return print("재학습을 시작할 필요가 없습니다")
    since = now.replace(hour=0, minute=0, second=0, microsecond=0).astimezone(timezone.utc)
    runs = api("GET", "/actions/workflows/retrain.yml/runs?" + urllib.parse.urlencode({"created": f">={since:%Y-%m-%dT%H:%M:%SZ}", "per_page": 50}))["workflow_runs"]
    busy = [x for x in runs if x["status"] != "completed"]
    recent = [x for x in runs if now - datetime.fromisoformat(x["created_at"]) < timedelta(minutes=GAP)]
    if busy or recent or len(runs) >= TRIES: return print(f"기다립니다: 오늘 {len(runs)}번 실행, 도는 중 {len(busy)}")
    api("POST", "/actions/workflows/retrain.yml/dispatches", {"ref": "main"})
    print("오늘 재학습이 아직이라 시작시켰습니다")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    what = sys.argv[1] if len(sys.argv) == 2 else ""
    if what == "need":
        need = str(needed(find()[1])).lower()
        print("오늘 재학습 필요:", need)
        if os.environ.get("GITHUB_OUTPUT"):
            with open(os.environ["GITHUB_OUTPUT"], "a") as o: o.write(f"need={need}\n")
    elif what in ("download", "upload", "nudge"): globals()[what]()
    else: sys.exit(__doc__)
