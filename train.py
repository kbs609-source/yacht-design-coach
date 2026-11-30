"""선체별로 분리한 UCI 요트 실험에서 잔여 저항 지표를 예측한다."""
from pathlib import Path
import json
import urllib.request
import zipfile
import io
import argparse
import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.model_selection import GroupShuffleSplit, GroupKFold, GridSearchCV
from sklearn.metrics import r2_score, mean_absolute_error, root_mean_squared_error

ROOT = Path(__file__).resolve().parent
FEATURES = ['lcb', 'cp', 'length_displacement', 'beam_draught', 'length_beam', 'froude']
COLUMNS = FEATURES + ['resistance']
SOURCE = 'https://archive.ics.uci.edu/static/public/243/yacht+hydrodynamics.zip'


def load_data():
    data = pd.read_csv(ROOT / 'data/yacht_hydrodynamics.data', sep=r'\s+', header=None, names=COLUMNS)
    numeric = data.apply(pd.to_numeric, errors='coerce')
    if not np.isfinite(numeric.to_numpy()).all() or numeric.resistance.lt(0).any():
        raise ValueError('원본 자료에 결측값 또는 유효하지 않은 수치가 있습니다.')
    return numeric


def scores(actual, prediction):
    return {'r2': float(r2_score(actual, prediction)),
            'mae': float(mean_absolute_error(actual, prediction)),
            'rmse': float(root_mean_squared_error(actual, prediction))}


def clipped_score(estimator, x, y):
    return r2_score(y, np.maximum(0, estimator.predict(x)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--download', action='store_true')
    args = parser.parse_args()
    if args.download:
        with urllib.request.urlopen(SOURCE, timeout=40) as response:
            source = zipfile.ZipFile(io.BytesIO(response.read()))
        (ROOT / 'data/yacht_hydrodynamics.data').write_bytes(source.read('yacht_hydrodynamics.data'))
    data = load_data()
    # 같은 선체의 다른 속도 기록이 학습과 시험에 섞이지 않도록 한다.
    groups = data.groupby(FEATURES[:5], sort=False).ngroup()
    train_idx, test_idx = next(GroupShuffleSplit(n_splits=1, test_size=.2, random_state=42)
                              .split(data[FEATURES], data.resistance, groups))
    x_train, y_train = data.loc[train_idx, FEATURES], data.loc[train_idx, 'resistance']
    x_test, y_test = data.loc[test_idx, FEATURES], data.loc[test_idx, 'resistance']
    candidates = [
        ('릿지 회귀', make_pipeline(StandardScaler(), Ridge()), {'ridge__alpha': [.1, 1, 10, 100]}),
        ('랜덤 포레스트', RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=1),
         {'max_depth': [5, None], 'min_samples_leaf': [1, 2, 4]}),
        ('그레이디언트 부스팅', GradientBoostingRegressor(random_state=42),
         {'n_estimators': [100, 200], 'max_depth': [2, 3], 'learning_rate': [.05, .1]})]
    models, estimators = [], []
    for name, estimator, grid in candidates:
        search = GridSearchCV(estimator, grid, cv=GroupKFold(n_splits=5), scoring=clipped_score,
                              return_train_score=True, error_score='raise')
        search.fit(x_train, y_train, groups=groups.iloc[train_idx])
        pos = search.best_index_
        models.append({'name': name, 'cv_r2': float(search.best_score_),
                       'cv_std': float(search.cv_results_['std_test_score'][pos]),
                       'train_r2': float(search.cv_results_['mean_train_score'][pos]),
                       'params': search.best_params_})
        estimators.append(search.best_estimator_)
    winner = max(range(len(models)), key=lambda i: models[i]['cv_r2'])
    model = estimators[winner]
    predicted = np.maximum(0, model.predict(x_test))
    bounds = {c: [float(data[c].min()), float(data[c].max())] for c in FEATURES}
    evaluation = {'rows': len(data), 'hulls': int(groups.nunique()),
                  'train_rows': len(train_idx), 'test_rows': len(test_idx),
                  'train_hulls': int(groups.iloc[train_idx].nunique()),
                  'test_hulls': int(groups.iloc[test_idx].nunique()),
                  'seed': 42, 'models': models, 'winner': models[winner]['name'],
                  'test': scores(y_test, predicted),
                  'mean_baseline': scores(y_test, np.repeat(y_train.mean(), len(y_test))),
                  'ranges': bounds}
    joblib.dump({'model': model, 'evaluation': evaluation}, ROOT / 'yacht_model.joblib', compress=3)
    folder = ROOT / 'analysis'; folder.mkdir(exist_ok=True)
    (folder / 'evaluation.json').write_text(json.dumps(evaluation, ensure_ascii=False, indent=2), encoding='utf-8')
    data.loc[test_idx].assign(predicted=predicted, hull_id=groups.iloc[test_idx]).to_csv(folder / 'test_predictions.csv', index=False)
    data.loc[train_idx].assign(hull_id=groups.iloc[train_idx]).to_csv(folder / 'training_data.csv', index=False)
    print(json.dumps(evaluation, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
