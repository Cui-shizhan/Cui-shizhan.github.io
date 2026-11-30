# -*- coding: utf-8 -*-
"""健康数据科学课程：WDBC乳腺肿块良恶性分类。运行：python analysis.py"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import mannwhitneyu
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (roc_curve, roc_auc_score, confusion_matrix, accuracy_score,
                             precision_score, recall_score, f1_score, ConfusionMatrixDisplay)
import shap

ROOT = Path(__file__).resolve().parent
FIG = ROOT / 'figures'; RES = ROOT / 'results'
FIG.mkdir(exist_ok=True); RES.mkdir(exist_ok=True)
SEED = 42
plt.rcParams.update({'figure.dpi': 120, 'savefig.dpi': 180, 'font.size': 10})

def save(name):
    plt.tight_layout(); plt.savefig(FIG / (name + '.png'), bbox_inches='tight'); plt.close()

# 1. 数据读取：使用sklearn内置的真实公开数据，并保存CSV供复现
raw = load_breast_cancer(as_frame=True)
df = raw.data.copy()
df['malignant'] = (raw.target == 0).astype(int)  # 1=恶性，0=良性
print(df.shape, df.columns.tolist())
print(df.head())
missing = int(df.isna().sum().sum()); duplicates = int(df.duplicated().sum())
print('缺失值、重复行：', missing, duplicates)
df.to_csv(RES / 'wdbc_data.csv', index=False)

# 2. 清洗：检查缺失、重复与无穷值；不任意剔除极端但有效的测量值
assert missing == 0 and duplicates == 0 and np.isfinite(df.to_numpy()).all()
X = df.drop(columns='malignant'); y = df['malignant']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3,
                                                     random_state=SEED, stratify=y)

# 3. 描述性统计：10项均值特征，秩和检验及BH多重检验校正
rows = []
for col in [c for c in X.columns if c.startswith('mean ')]:
    a = df.loc[y == 0, col]; b = df.loc[y == 1, col]
    summary = lambda v: f'{v.median():.4g} ({v.quantile(.25):.4g}, {v.quantile(.75):.4g})'
    rows.append({'feature':col, 'benign':summary(a), 'malignant':summary(b),
                 'p':mannwhitneyu(a,b,alternative='two-sided').pvalue})
stats = pd.DataFrame(rows); stats['p_fdr'] = multipletests(stats['p'], method='fdr_bh')[1]
stats.to_csv(RES / 'group_statistics.csv', index=False)
# 探索性多因素Logistic：预先选取不同维度的三个特征，避免半径、周长、面积同时进入
selected = ['mean radius','mean texture','mean smoothness']
z = pd.DataFrame(StandardScaler().fit_transform(X[selected]), columns=selected, index=X.index)
fit = sm.Logit(y, sm.add_constant(z)).fit(disp=False)
ci = fit.conf_int(); reg = pd.DataFrame({'feature':fit.params.index,'OR':np.exp(fit.params.values),
                'lower':np.exp(ci[0].values),'upper':np.exp(ci[1].values),'p':fit.pvalues.values})
reg.to_csv(RES / 'logistic_associations.csv', index=False)
(RES/'statsmodels_summary.txt').write_text(fit.summary().as_text(),encoding='utf-8')

plt.figure(figsize=(5,3.4)); plt.bar(['Benign','Malignant'], [sum(y==0),sum(y==1)], color=['#5897a6','#cc795b'])
plt.ylabel('Number of samples'); save('class_distribution')
plt.figure(figsize=(5.5,3.8)); plt.boxplot([X.loc[y==0,'mean radius'],X.loc[y==1,'mean radius']], tick_labels=['Benign','Malignant']); plt.ylabel('Mean radius'); save('radius_boxplot')
plt.figure(figsize=(5.5,3.8));
for k,label,color in [(0,'Benign','#5897a6'),(1,'Malignant','#cc795b')]:
    plt.scatter(X.loc[y==k,'mean radius'],X.loc[y==k,'mean texture'],s=12,alpha=.65,label=label,c=color)
plt.xlabel('Mean radius');plt.ylabel('Mean texture');plt.legend();save('scatter')

# 4. 模型：训练集内部标准化和交叉验证，不使用测试集拟合预处理器
models = {'Logistic regression':Pipeline([('scaler',StandardScaler()),('model',LogisticRegression(max_iter=3000,random_state=SEED))]),
          'Random forest':RandomForestClassifier(n_estimators=300,random_state=SEED,n_jobs=1)}
cv = StratifiedKFold(n_splits=5,shuffle=True,random_state=SEED)
metrics=[]; curves={}; cms={}
for name,model in models.items():
    scores=cross_val_score(model,X_train,y_train,scoring='roc_auc',cv=cv)
    model.fit(X_train,y_train); prob=model.predict_proba(X_test)[:,1]; pred=(prob>=.5).astype(int)
    tn,fp,fn,tp=confusion_matrix(y_test,pred,labels=[0,1]).ravel()
    metrics.append({'model':name,'cv_auc':scores.mean(),'cv_sd':scores.std(ddof=1),'auc':roc_auc_score(y_test,prob),
                    'accuracy':accuracy_score(y_test,pred),'sensitivity':recall_score(y_test,pred),
                    'specificity':tn/(tn+fp),'precision':precision_score(y_test,pred),'f1':f1_score(y_test,pred),
                    'TN':int(tn),'FP':int(fp),'FN':int(fn),'TP':int(tp)})
    curves[name]=roc_curve(y_test,prob); cms[name]=np.array([[tn,fp],[fn,tp]])
pd.DataFrame(metrics).to_csv(RES/'model_metrics.csv',index=False)
plt.figure(figsize=(5.5,4.3))
for m in metrics:
    fpr,tpr,_=curves[m['model']];plt.plot(fpr,tpr,label=f"{m['model']} (AUC={m['auc']:.3f})")
plt.plot([0,1],[0,1],'--',color='gray');plt.xlabel('False positive rate');plt.ylabel('True positive rate');plt.legend(loc='lower right');save('roc')
for name,cm in cms.items():
    fig,ax=plt.subplots(figsize=(4.2,3.8));ConfusionMatrixDisplay(cm,display_labels=['Benign','Malignant']).plot(ax=ax,cmap='Blues',colorbar=False);ax.set_title(name);save('cm_lr' if name.startswith('Logistic') else 'cm_rf')

# 5. SHAP：解释逻辑回归的log-odds，背景数据仅来自训练集
lr=models['Logistic regression']; scaler=lr.named_steps['scaler']; model=lr.named_steps['model']
train_z=scaler.transform(X_train); test_z=scaler.transform(X_test)
explainer=shap.LinearExplainer(model,train_z)
sv=explainer(test_z); sv.feature_names=list(X.columns)
importance=pd.Series(np.abs(sv.values).mean(axis=0),index=X.columns).sort_values(ascending=False)
importance.rename('mean_abs_shap').to_csv(RES/'shap_importance.csv')
shap.plots.beeswarm(sv,max_display=10,show=False);save('shap_beeswarm')
plt.figure(figsize=(6,4)); importance.head(10).sort_values().plot.barh(color='#43828e');plt.xlabel('Mean absolute SHAP (log-odds)');save('shap_bar')
meta={'n':len(df),'features':X.shape[1],'benign':int(sum(y==0)),'malignant':int(sum(y==1)), 'missing':missing,'duplicates':duplicates,'train':len(X_train),'test':len(X_test),'train_malignant':int(y_train.sum()),'test_malignant':int(y_test.sum()),'metrics':metrics,'top_shap':importance.head(5).index.tolist()}
(RES/'summary.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
print(json.dumps(meta,indent=2))
