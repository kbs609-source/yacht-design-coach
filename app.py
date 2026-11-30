"""선체 저항 지표를 예측하고 속도별 변화 및 설계 대안을 비교한다."""
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
FEATURES = ['lcb', 'cp', 'length_displacement', 'beam_draught', 'length_beam', 'froude']
GEOMETRY = FEATURES[:5]


def load_hulls():
    data = pd.read_csv(ROOT / 'data/yacht_hydrodynamics.data', sep=r'\s+', header=None,
                       names=FEATURES + ['resistance'])
    return data[GEOMETRY].drop_duplicates().reset_index(drop=True)


def ask_number(label, low, high):
    while True:
        try:
            value = float(input(f'{label} ({low}~{high}): '))
            if np.isfinite(value) and low <= value <= high:
                return value
        except ValueError:
            pass
        print('표시된 범위 안의 숫자를 입력하세요.')


def choose_hull(hulls):
    print('공개 실험의 선체 번호는 1~22입니다. Enter를 누르면 1번을 씁니다.')
    while True:
        text = input('선체 번호: ').strip() or '1'
        try:
            index = int(text) - 1
            if 0 <= index < len(hulls):
                return hulls.iloc[index].to_dict()
        except ValueError:
            pass
        print('1~22의 정수를 입력하세요.')


def predict(model, frame):
    return np.maximum(0, model.predict(frame[FEATURES]))


def single(artifact, hulls):
    print('1. 공개 실험 선체 선택  2. 설계 계수 직접 입력')
    mode = input('Enter = 1: ').strip()
    if mode == '2':
        hull = {c: ask_number(c, *artifact['evaluation']['ranges'][c]) for c in GEOMETRY}
        print('개별 입력 범위에 맞아도 새로운 조합은 별도의 실험 검증이 필요합니다.')
    elif mode in ('', '1'):
        hull = choose_hull(hulls)
    else:
        print('1 또는 2를 선택하세요.')
        return
    hull['froude'] = ask_number('프루드 수 Fn', .125, .45)
    value = predict(artifact['model'], pd.DataFrame([hull]))[0]
    print(f'예상 잔여 저항 지표: {value:.3f} (원자료 척도)')


def speed_comparison(artifact, hulls):
    hull = choose_hull(hulls)
    numbers = np.round(np.arange(.125, .4501, .025), 3)
    frame = pd.DataFrame([dict(hull, froude=float(fn)) for fn in numbers])
    values = predict(artifact['model'], frame)
    limit = ask_number('비교할 저항 지표의 상한', 0, 1000)
    print('Fn | 예상 잔여 저항 지표 | 입력 상한 이내')
    for fn, value in zip(numbers, values):
        print(f'{fn:.3f} | {value:.3f} | {"예" if value <= limit else "아니오"}')
    eligible = numbers[values <= limit]
    if len(eligible):
        print(f'검토한 속도 중 상한을 만족하는 가장 큰 Fn: {eligible.max():.3f}')
    else:
        print('검토한 속도 중 상한을 만족하는 값이 없습니다.')


def compare_designs(artifact):
    raw = input('설계안 CSV 경로 (Enter = 예시 세 안): ').strip().strip('\"\'')
    path = Path(raw).expanduser() if raw else ROOT / 'data/example_designs.csv'
    try:
        data = pd.read_csv(path, dtype=str, keep_default_na=False)
        if not all(c in data.columns for c in ['design_id', *GEOMETRY]):
            raise ValueError('design_id와 다섯 선체 계수 열이 필요합니다.')
        valid, names = [], []
        for position, row in data.iterrows():
            try:
                values = {c: float(row[c]) for c in GEOMETRY}
                if not row.design_id.strip() or not all(np.isfinite(v) and artifact['evaluation']['ranges'][c][0] <= v <= artifact['evaluation']['ranges'][c][1] for c, v in values.items()):
                    raise ValueError('설계 계수 범위 또는 이름 확인 필요')
                valid.append(values); names.append(row.design_id)
            except ValueError as error:
                print(f'{position+2}행 제외 — {error}')
    except (OSError, UnicodeError, ValueError, pd.errors.ParserError) as error:
        print(f'목록을 읽을 수 없습니다. {error}')
        return
    if not valid:
        print('유효한 설계안이 없습니다.')
        return
    fn = ask_number('모든 설계에 적용할 같은 Fn', .125, .45)
    frame = pd.DataFrame(valid).assign(froude=fn)
    results = list(zip(names, predict(artifact['model'], frame)))
    results.sort(key=lambda row: row[1])
    print('설계안 | 예상 잔여 저항 지표 (낮은 순서)')
    for name, value in results:
        print(f'{name} | {value:.3f}')
    print('실험에서 확인된 선체와 다른 조합은 추가 검증이 필요합니다.')


def main():
    path = ROOT / 'yacht_model.joblib'
    if not path.is_file():
        raise SystemExit('python train.py를 먼저 실행하세요.')
    artifact = joblib.load(path)
    hulls = load_hulls()
    print('소형 요트 선체 설계 도우미 | 실험 범위 안의 잔여 저항 비교')
    print('Fn은 무차원 속도입니다. 출력은 UCI 원자료의 잔여 저항 지표 척도입니다.')
    try:
        while True:
            print('\n1. 저항 예측  2. 속도별 비교  3. 설계안 비교  0. 종료')
            choice = input('메뉴: ').strip()
            if choice == '0':
                return
            if choice == '1':
                single(artifact, hulls)
            elif choice == '2':
                speed_comparison(artifact, hulls)
            elif choice == '3':
                compare_designs(artifact)
            else:
                print('메뉴 번호를 입력하세요.')
    except (EOFError, KeyboardInterrupt):
        print('\n프로그램을 종료합니다.')


if __name__ == '__main__':
    main()
