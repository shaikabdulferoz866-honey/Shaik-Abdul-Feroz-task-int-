"""Train, compare and evaluate digit classifiers."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import joblib
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.preprocessing import FunctionTransformer
from sklearn.pipeline import make_pipeline
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score,f1_score,classification_report,ConfusionMatrixDisplay
from pipeline import load_data,clean_data,PIXELS,LABELS,scale_pixels
ROOT=Path(__file__).resolve().parent; OUT=ROOT/'outputs'
def save(name):
    plt.tight_layout(); plt.savefig(OUT/name,dpi=140,bbox_inches='tight'); plt.close()
def run():
    OUT.mkdir(exist_ok=True); (ROOT/'data').mkdir(exist_ok=True)
    raw=load_data(); raw.to_csv(ROOT/'data/digits.csv',index=False)
    df,log=clean_data(raw); df.to_csv(OUT/'cleaned_digits.csv',index=False)
    X=df[PIXELS].to_numpy(); y=df.digit.to_numpy()
    tr,te=train_test_split(np.arange(len(y)),test_size=.2,stratify=y,random_state=42)
    models={'Dummy baseline':DummyClassifier(strategy='most_frequent'),'SVM (RBF)':SVC(C=10,gamma='scale'),'MLP':MLPClassifier(hidden_layer_sizes=(64,32),max_iter=350,random_state=42,early_stopping=True)}
    cv=StratifiedKFold(5,shuffle=True,random_state=42); rows=[]; pipes={}
    for name,est in models.items():
        pipe=make_pipeline(FunctionTransformer(scale_pixels),est)
        scores=cross_validate(pipe,X[tr],y[tr],cv=cv,scoring={'accuracy':'accuracy','f1':'f1_macro'},n_jobs=1)
        rows.append(dict(model=name,cv_accuracy=scores['test_accuracy'].mean(),cv_macro_f1=scores['test_f1'].mean(),cv_f1_std=scores['test_f1'].std())); pipes[name]=pipe
    comp=pd.DataFrame(rows).sort_values('cv_macro_f1',ascending=False); best=comp.iloc[0].model
    model=pipes[best].fit(X[tr],y[tr]); pred=model.predict(X[te])
    rep=pd.DataFrame(classification_report(y[te],pred,labels=LABELS,output_dict=True,zero_division=0)).T
    comp.to_csv(OUT/'model_comparison.csv',index=False); rep.to_csv(OUT/'classification_report.csv')
    pd.DataFrame({'row_index':te,'actual':y[te],'predicted':pred}).to_csv(OUT/'test_predictions.csv',index=False)
    pd.DataFrame({'row_index':np.r_[tr,te],'split':['train']*len(tr)+['test']*len(te)}).to_csv(OUT/'splits.csv',index=False)
    metrics={**log,'train_records':len(tr),'test_records':len(te),'selected_model':best,'accuracy':accuracy_score(y[te],pred),'macro_f1':f1_score(y[te],pred,average='macro'),'weighted_f1':f1_score(y[te],pred,average='weighted'),'correct_predictions':int((pred==y[te]).sum()),'cv_macro_f1':float(comp.iloc[0].cv_macro_f1)}
    (OUT/'metrics.json').write_text(json.dumps(metrics,indent=2)); (OUT/'cleaning_log.json').write_text(json.dumps(log,indent=2)); joblib.dump(model,OUT/'digit_model.joblib',compress=3)
    plt.figure(figsize=(8,3.6)); plt.bar(LABELS,np.bincount(y,minlength=10)); plt.xticks(LABELS); plt.xlabel('Digit'); plt.ylabel('Samples'); plt.title('Digit class distribution'); save('01_class_distribution.png')
    fig,axes=plt.subplots(2,5,figsize=(8,3.5))
    for digit,ax in enumerate(axes.flat):
        ax.imshow(X[np.flatnonzero(y==digit)[0]].reshape(8,8),cmap='gray',vmin=0,vmax=16); ax.set_title(str(digit)); ax.axis('off')
    fig.suptitle('Real handwritten digit examples'); save('02_dataset_examples.png')
    plt.figure(figsize=(7,4)); plt.bar(comp.model,comp.cv_macro_f1,yerr=comp.cv_f1_std,capsize=4); plt.ylim(0,1.1); plt.ylabel('Macro F1'); plt.title('Five-fold training cross-validation'); save('03_model_comparison.png')
    fig,ax=plt.subplots(figsize=(7,6)); ConfusionMatrixDisplay.from_predictions(y[te],pred,labels=LABELS,ax=ax,cmap='Blues',colorbar=False); ax.set_title('Held-out test confusion matrix'); save('04_confusion_matrix.png')
    rep.loc[[str(i) for i in LABELS],['precision','recall','f1-score']].plot.bar(figsize=(9,4)); plt.ylim(0,1.08); plt.xlabel('Digit'); plt.ylabel('Score'); plt.title('Per-digit test metrics'); save('05_class_metrics.png')
    fig,axes=plt.subplots(3,5,figsize=(9,5.5))
    for j,ax in enumerate(axes.flat):
        ax.imshow(X[te[j]].reshape(8,8),cmap='gray',vmin=0,vmax=16); ax.set_title(f'True {y[te[j]]} | Pred {pred[j]}',fontsize=9); ax.axis('off')
    fig.suptitle('Held-out digit predictions'); save('06_prediction_examples.png')
    wrong=np.flatnonzero(pred!=y[te]); fig,axes=plt.subplots(2,5,figsize=(9,3.8))
    for ax in axes.flat: ax.axis('off')
    for j,ax in zip(wrong,axes.flat):
        ax.imshow(X[te[j]].reshape(8,8),cmap='gray',vmin=0,vmax=16); ax.set_title(f'True {y[te[j]]} | Pred {pred[j]}',fontsize=9); ax.axis('on'); ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle(f'Misclassified examples ({len(wrong)} total)'); save('07_errors.png')
    from PIL import Image
    Image.fromarray(np.rint(X[te[0]].reshape(8,8)*255/16).astype('uint8')).save(ROOT/'data/sample_digit.png')
    (OUT/'insights.md').write_text(f'''# Results and insights\n\n- {len(df)} valid digit images remained after validation; {log['duplicates_removed']} repeated pixel vectors were removed.\n- {log['ink_outliers_retained']} unusual ink totals were flagged and retained because writing variation is legitimate.\n- {best} had the highest five-fold training macro F1 ({metrics['cv_macro_f1']:.4f}).\n- Held-out accuracy was {metrics['accuracy']:.2%}, with macro F1 {metrics['macro_f1']:.4f}.\n- {metrics['correct_predictions']} of {len(te)} test images were correctly classified.\n- Inspect the confusion matrix and error gallery to understand ambiguous handwriting.\n- Results are limited to the 8x8 UCI-derived dataset; writer identifiers are unavailable, and custom photos have not been independently evaluated.\n''')
    return metrics
if __name__=='__main__': print(json.dumps(run(),indent=2))
