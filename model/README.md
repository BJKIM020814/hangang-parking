# 여의도한강공원 1·3주차장 자동 재학습과 예측 저장

GitHub Actions 에서 돌아간다. 웹은 모델이 아니라 Supabase 의 `parking_prediction` 표를 읽는다.

| 언제 | 워크플로 | 하는 일 |
|---|---|---|
| 10분마다 | `collect.yml` | 실측 수집 → `predict`: 예측해서 표에 저장 → `retrain_check`: 오늘 재학습이 빠졌으면 시작 |
| 매일 0시 10분 (예비 0:40, 1:40, 4:10) | `retrain.yml` | 일별 이용 현황 받기 → 재학습 → 점검 → Release 의 모델 교체 |

## 파일

| 파일 | 하는 일 |
|---|---|
| `forecast.py`, `parking_model.py`, `train.py`, `holidays.json` | 예측과 학습. 개발 PC 에서 검증한 코드이며 자료 경로만 다르다 |
| `auto_train.py` | 재학습. 점검을 통과한 모델만 바꾼다. 기록은 `auto_train.log` |
| `collect_daily.py` | 일별 이용 현황을 받아 `train_data/` 에 저장 |
| `publish.py` | 예측을 표에 저장 |
| `publish_actual.py` | 수집한 실제 대수를 `parking_actual` 표에 저장 (관리자 화면의 실측·정확도용) |
| `release.py` | 모델을 Release `parking-models` 의 파일 하나로 보관 |
| `train_data/` | 학습 자료. 실시간 실측은 2026-12-16~21 만 있고, 그 뒤는 저장소의 `data/` 를 모두 읽는다 |

## 필요한 Secrets

`SEOUL_API_KEY`, `SUPABASE_URL`, `SUPABASE_SERVICE_ROLE_KEY`

## 시험

```bash
pip install -r requirements.txt         # Python 3.14
python auto_train.py                    # models/ 에 모델 만들기
python publish.py --dry-run             # 저장하지 않고 넣을 행만 보기
```

## 손으로 챙길 것

- 새 공휴일은 `holidays.json` 에 추가한다. 빠지면 평일로 예측한다.
- `train_data/` 의 기상청 날씨는 2026-12-27 까지다. 그 뒤는 Open-Meteo 의 지난 92일로 채우므로 2027년 3월 말 전에 파일을 갱신해야 한다.
- 계절관측(벚꽃·단풍)과 미세먼지 파일은 자동으로 갱신되지 않는다.

자료 출처: 서울 열린데이터광장, 기상청, 서울시 대기환경정보, 한강공원 통합주차포털, Open-Meteo
