"""그래프와 학습 선체의 PCA 탐색 결과를 저장한다."""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from train import ROOT, FEATURES


def main():
    folder = ROOT / 'analysis'
    train = pd.read_csv(folder / 'training_data.csv')
    test = pd.read_csv(folder / 'test_predictions.csv')
    report = json.loads((folder / 'evaluation.json').read_text(encoding='utf-8'))
    hulls = train[FEATURES[:5]].drop_duplicates()
    pca = PCA(n_components=2)
    points = pca.fit_transform(StandardScaler().fit_transform(hulls))
    (folder / 'pca_summary.json').write_text(json.dumps({'training_hulls': len(hulls),
        'explained_variance_ratio': pca.explained_variance_ratio_.tolist(),
        'purpose': '학습 선체의 형상 차이 시각화. 회귀모델의 입력을 축소하지 않음.'},ensure_ascii=False,indent=2),encoding='utf-8')
    fig, axes = plt.subplots(2, 2, figsize=(10, 7.3))
    axes[0,0].scatter(train.froude, train.resistance, s=12, alpha=.5, color='#336C98')
    axes[0,0].set(xlabel='Froude number (Fn)', ylabel='Residuary resistance (source scale)',title='Training experiments (17 hulls)')
    axes[0,1].scatter(test.resistance, test.predicted, s=18, alpha=.65, color='#336C98')
    bound=max(test.resistance.max(),test.predicted.max())
    axes[0,1].plot([0,bound],[0,bound],color='#666666',ls='--')
    axes[0,1].set(xlabel='Actual resistance',ylabel='Predicted resistance',title='Unseen-hull test (5 hulls, 70 rows)')
    x=np.arange(3);width=.36;rows=report['models']
    axes[1,0].bar(x-width/2,[r['train_r2'] for r in rows],width,label='Train',color='#336C98')
    axes[1,0].bar(x+width/2,[r['cv_r2'] for r in rows],width,label='Group CV',color='#D9A743')
    axes[1,0].set(xticks=x,xticklabels=['Ridge','Forest','Boosting'],ylim=(0,1.05),ylabel='R-squared',title='Model comparison on training hulls')
    axes[1,0].legend(frameon=False)
    axes[1,1].scatter(points[:,0],points[:,1],color='#336C98')
    for i,(a,b) in enumerate(points):axes[1,1].annotate(str(i+1),(a,b),xytext=(4,3),textcoords='offset points',fontsize=8)
    ratios=pca.explained_variance_ratio_
    axes[1,1].set(xlabel=f'PC1 ({ratios[0]:.1%})',ylabel=f'PC2 ({ratios[1]:.1%})',title='PCA of standardized training hulls')
    for ax in axes.flat:
        ax.spines['top'].set_visible(False);ax.spines['right'].set_visible(False)
    fig.tight_layout();fig.savefig(folder / 'analysis_charts.png',dpi=180);plt.close(fig)
    print(json.dumps({'pca':ratios.tolist()},ensure_ascii=False))


if __name__ == '__main__':
    main()
