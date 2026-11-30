# 소형 요트 선체 설계 도우미

공개 요트 실험 자료의 잔여 저항 지표를 예측하고, 속도 조건과 설계안을 비교하는 Python 프로그램이다.

## 실행

Python 3.12에서 확인했다. 압축을 풀어 VS Code에서 이 README와 app.py가 있는 폴더를 연다. macOS 터미널에서 한 줄씩 실행한다.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python app.py
```

`python3 --version`이 3.12이면 첫 줄에 `python3`을 사용해도 된다. Windows에서는 첫 두 줄 대신 `py -3.12 -m venv .venv`와 `.\.venv\Scripts\Activate.ps1`을 사용한다.

저장한 모델을 동봉했다. 학습을 다시 실행하려면 `python train.py`, 분석 그래프를 다시 그리려면 `python visualize.py`를 실행한다. `python train.py --download`는 공식 원본을 다시 다운로드한다.

## 세 기능

| 메뉴 | 동작 | 실행 예 |
|---|---|---|
| 1 | 공개 선체를 선택하거나 직접 계수를 넣어 저항 예측 | Enter로 기본 모드와 1번 선체 선택 → Fn 0.3 → 3.958 |
| 2 | 선체 하나의 속도별 저항과 사용자 상한 비교 | 1번 선체, 상한 5 → 검토한 Fn 중 최대 0.300 |
| 3 | 같은 Fn에서 여러 설계안을 저항이 작은 순서로 정렬 | CSV 경로에 Enter → Fn 0.3 → C, B, A 순서 |

CSV의 예시는 `data/example_designs.csv`다. 형상 계수는 실험 선체 세 개에서 가져왔고 설계안 이름 A·B·C는 시연용이다. CSV에는 `design_id,lcb,cp,length_displacement,beam_draught,length_beam`이 필요하다. Fn은 메뉴에서 한 번 받아 모든 설계에 동일하게 적용한다.

## 평가

308행은 선체 22종에서 속도 14개씩 얻은 자료다. 같은 선체의 행이 학습과 시험에 섞이지 않도록 17종 238행으로만 5겹 그룹 교차검증과 튜닝을 하고 5종 70행으로 평가했다. 난수 시드는 42다.

| 모델 | 학습 평균 R² | 그룹 교차검증 평균 R² |
|---|---:|---:|
| 릿지 회귀 | 0.7094 | 0.7095 |
| 랜덤 포레스트 | 0.9991 | 0.9945 |
| 그레이디언트 부스팅 | 0.9994 | 0.9964 |

교차검증으로 선택한 부스팅의 별도 시험 결과는 R² 0.9958, MAE 0.5400, RMSE 1.0271이다. R²는 정답률과 다른 회귀 지표다. 원자료 척도를 그대로 사용했다. 실험 범위 안의 저항 비교를 위한 프로그램이며, 다른 선종과 파도 조건은 검증 범위 밖이다.

## 수업 내용 적용

- 3장 — Pandas 열 선택, 숫자·결측 검사, 선체별 그룹 구성
- 4장 — Fn–저항 산점도, 실제값–예측값, 학습·검증 결과 시각화
- 5장 — 공개 파일 수집과 재다운로드, CSV 저장, 출처·이용 조건 기록
- 6장 — 회귀 문제, 별도 시험, R²·MAE·RMSE
- 7장 — 릿지, 표준화 파이프라인, 그룹 교차검증, 그리드 탐색, 과대적합 비교
- 8장 — 랜덤 포레스트와 그레이디언트 부스팅 비교
- 9장 — 학습 선체 17종의 표준화한 형상 계수를 PCA로 탐색. 회귀 입력을 줄이지 않았으며 PCA 그래프는 형상 차이 설명용이다.

그래프는 `analysis/analysis_charts.png`, 수치는 `analysis/evaluation.json`과 `analysis/pca_summary.json`에 있다. 데이터 정의와 라이선스는 `data/SOURCE.md`에 있다.
