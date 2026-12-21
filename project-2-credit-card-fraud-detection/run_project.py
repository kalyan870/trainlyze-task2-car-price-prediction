import pandas as pd, numpy as np, matplotlib.pyplot as plt, seaborn as sns, json
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_curve, confusion_matrix, classification_report, precision_score, recall_score, f1_score, average_precision_score
from imblearn.under_sampling import RandomUnderSampler
from pathlib import Path
ROOT=Path(__file__).resolve().parent
D=ROOT/'data'; F=ROOT/'figures';F.mkdir(exist_ok=True)
url='https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv'
p=D/'creditcard.csv'
if not p.exists(): p.parent.mkdir(exist_ok=True); pd.read_csv(url).to_csv(p,index=False)
df=pd.read_csv(p); X=df.drop(columns='Class'); y=df.Class
Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.2,random_state=42,stratify=y)
rus=RandomUnderSampler(random_state=42); Xb,yb=rus.fit_resample(Xtr,ytr)
model=make_pipeline(StandardScaler(),LogisticRegression(max_iter=2000,class_weight='balanced',random_state=42));model.fit(Xb,yb)
prob=model.predict_proba(Xte)[:,1]; precision,recall,thresholds=precision_recall_curve(yte,prob)
# Choose threshold with recall >= 0.90 and maximum precision; falls back to max F1.
valid=np.where(recall[:-1]>=.90)[0]; idx=valid[np.argmax(precision[valid])] if len(valid) else np.argmax(2*precision[:-1]*recall[:-1]/np.maximum(precision[:-1]+recall[:-1],1e-12)); threshold=float(thresholds[idx]); pred=(prob>=threshold).astype(int)
cm=confusion_matrix(yte,pred); metrics={'dataset_rows':len(df),'fraud_count':int(y.sum()),'fraud_rate':float(y.mean()),'train_rows':len(ytr),'test_rows':len(yte),'undersampled_train_rows':len(yb),'threshold':threshold,'precision':float(precision_score(yte,pred)),'recall':float(recall_score(yte,pred)),'f1':float(f1_score(yte,pred)),'average_precision':float(average_precision_score(yte,prob)),'false_negatives':int(cm[1,0]),'true_positives':int(cm[1,1]),'true_negatives':int(cm[0,0]),'false_positives':int(cm[0,1])}
(ROOT/'metrics.json').write_text(json.dumps(metrics,indent=2))
fig,ax=plt.subplots(1,2,figsize=(12,4));y.value_counts().sort_index().plot.bar(ax=ax[0],color=['#4c78a8','#e45756']);ax[0].set_xticklabels(['Genuine','Fraud'],rotation=0);ax[0].set_title('Real class distribution');ax[0].set_ylabel('Transactions');sns.heatmap(cm,annot=True,fmt=',d',cmap='Blues',xticklabels=['Genuine','Fraud'],yticklabels=['Genuine','Fraud'],ax=ax[1]);ax[1].set(xlabel='Predicted',ylabel='Actual',title=f'Confusion matrix (threshold={threshold:.3f})');fig.tight_layout();fig.savefig(F/'class_and_confusion.png',dpi=160);plt.close(fig)
plt.figure(figsize=(7,5));plt.plot(recall,precision,label=f'AP={metrics["average_precision"]:.3f}');plt.axvline(metrics['recall'],ls='--',c='gray',label=f'Chosen recall={metrics["recall"]:.3f}');plt.xlabel('Recall');plt.ylabel('Precision');plt.title('Precision–Recall curve (natural imbalanced test set)');plt.legend();plt.grid(alpha=.2);plt.tight_layout();plt.savefig(F/'precision_recall.png',dpi=160);plt.close()
print(json.dumps(metrics,indent=2))

