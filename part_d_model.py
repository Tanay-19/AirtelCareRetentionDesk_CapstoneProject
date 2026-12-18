import os,json,time
import numpy as np,pandas as pd
from sklearn.model_selection import train_test_split,StratifiedKFold,cross_validate,cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier,GradientBoostingClassifier
from sklearn.metrics import accuracy_score,recall_score,precision_score,f1_score,roc_auc_score
from imblearn.over_sampling import SMOTE

SEED=42
def pipe(model): return make_pipeline(SimpleImputer(strategy="median"),StandardScaler(),model)
def main():
    os.makedirs("outputs",exist_ok=True)
    df=pd.read_csv("outputs/subscriber_features.csv")
    candidates=["tenure_months","monthly_charges_inr","support_calls_30d","autopay","tickets_90d","avg_resolution_hours","high_priority_tickets","usage_change_pct","usage_3m_avg_gb","line","contract"]
    df["tickets_90d"]=df.tickets_90d.fillna(0); df["high_priority_tickets"]=df.high_priority_tickets.fillna(0)
    X=pd.get_dummies(df[candidates],columns=["line","contract"],drop_first=True).astype(float)
    y=df.churned.astype(int)
    X_train,X_test,y_train,y_test,idx_train,idx_test=train_test_split(X,y,np.arange(len(y)),test_size=.2,random_state=42,stratify=y)
    lazy=(y_test==0).mean()
    sm=SMOTE(random_state=42)
    X_imp=SimpleImputer(strategy="median").fit(X_train)
    Xtr=X_imp.transform(X_train); Xte=X_imp.transform(X_test)
    scaler=StandardScaler().fit(Xtr); Xtr_s=scaler.transform(Xtr); Xte_s=scaler.transform(Xte)
    Xsm,ysm=sm.fit_resample(Xtr_s,y_train)
    baseline={"train_rows":len(X_train),"test_rows":len(X_test),"train_churners":int(y_train.sum()),"test_churners":int(y_test.sum()),
      "lazy_accuracy":float(lazy),"lazy_recall":0.0,"smote_train_rows":len(Xsm),"smote_train_churners":int(ysm.sum())}
    with open("outputs/split_and_baseline.json","w") as f: json.dump(baseline,f,indent=2)
    # Leakage scan uses all rows by explicit brief instruction.
    leak_cols=["retention_offer_declined","cancellation_reason"]
    scan=[]
    for c in [*candidates[:9],*leak_cols]:
        z=df[c].notna().astype(int) if c=="cancellation_reason" else pd.to_numeric(df[c],errors="coerce").fillna(pd.to_numeric(df[c],errors="coerce").median())
        auc=roc_auc_score(y,z); auc=max(auc,1-auc)
        scan.append((c,auc,auc>=.90))
    pd.DataFrame(scan,columns=["feature","single_feature_auc","flagged"]).to_csv("outputs/leakage_scan.csv",index=False)
    clean_model=pipe(LogisticRegression(max_iter=1000,random_state=42))
    clean_model.fit(X_train,y_train); clean_prob=clean_model.predict_proba(X_test)[:,1]
    leakX=X.copy()
    leakX["retention_offer_declined"]=df.retention_offer_declined.astype(float)
    leakX["cancellation_reason"]=df.cancellation_reason.notna().astype(float)
    lxtr,lxte,lytr,lyte=train_test_split(leakX,y,test_size=.2,random_state=42,stratify=y)
    leak_model=pipe(LogisticRegression(max_iter=1000,random_state=42)).fit(lxtr,lytr)
    leak_auc=roc_auc_score(lyte,leak_model.predict_proba(lxte)[:,1])
    clean_coef=np.abs(clean_model[-1].coef_[0]); leak_coef=np.abs(leak_model[-1].coef_[0])
    pd.DataFrame([("clean",roc_auc_score(y_test,clean_prob),clean_coef.max(),np.median(clean_coef[clean_coef!=clean_coef.max()])),
      ("with_leaks",leak_auc,leak_coef.max(),np.median(np.sort(leak_coef)[:-1]))],
      columns=["variant","test_auc","largest_abs_coefficient","median_abs_other_coefficients"]).to_csv("outputs/leakage_model_comparison.csv",index=False)
    models=[
      ("lr",LogisticRegression(max_iter=1000,random_state=42)),
      *[(f"knn_k{k}",KNeighborsClassifier(n_neighbors=k)) for k in [3,5,7,9,11]],
      ("knn_k7_manhattan",KNeighborsClassifier(n_neighbors=7,p=1)),
      ("dt_entropy",DecisionTreeClassifier(criterion="entropy",random_state=42)),
      ("dt_gini",DecisionTreeClassifier(criterion="gini",random_state=42)),
      ("dt_entropy_d4",DecisionTreeClassifier(criterion="entropy",max_depth=4,random_state=42)),
      *[(f"rf_{n}",RandomForestClassifier(n_estimators=n,random_state=42)) for n in [10,20,50,100]],
      ("gb_lr0.1",GradientBoostingClassifier(learning_rate=.1,max_depth=3,n_estimators=100,random_state=42)),
      ("gb_lr0.5",GradientBoostingClassifier(learning_rate=.5,max_depth=3,n_estimators=100,random_state=42))]
    cv=StratifiedKFold(5,shuffle=True,random_state=42)
    rows=[]
    for name,model in models:
        start=time.perf_counter()
        scores=cross_validate(pipe(model),X_train,y_train,cv=cv,scoring={"f1":"f1","auc":"roc_auc","accuracy":"accuracy"},return_train_score=True,n_jobs=None)
        rows.append((name,scores["test_f1"].mean(),scores["test_f1"].std(ddof=1),scores["test_auc"].mean(),scores["test_auc"].std(ddof=1),
          scores["test_auc"].mean()-2*scores["test_auc"].std(ddof=1),scores["test_auc"].mean()+2*scores["test_auc"].std(ddof=1),
          scores["test_accuracy"].mean(),scores["train_accuracy"].mean(),(time.perf_counter()-start)/5))
    pd.DataFrame(rows,columns=["model","cv_f1_mean","cv_f1_std","cv_auc_mean","cv_auc_std","cv_auc_low","cv_auc_high","cv_accuracy_mean","train_accuracy_mean","fit_seconds_mean"]).to_csv("outputs/model_comparison.csv",index=False)
    # Imbalance strategies: imputation/scaling fit on train only, SMOTE train only.
    strategies=[]
    for name,model,trainx,trainy in [
      ("none",LogisticRegression(max_iter=1000,random_state=42),Xtr_s,y_train),
      ("class_weight_balanced",LogisticRegression(max_iter=1000,random_state=42,class_weight="balanced"),Xtr_s,y_train),
      ("smote",LogisticRegression(max_iter=1000,random_state=42),Xsm,ysm)]:
        model.fit(trainx,trainy); pred=model.predict(Xte_s); prob=model.predict_proba(Xte_s)[:,1]
        strategies.append((name,accuracy_score(y_test,pred),precision_score(y_test,pred,zero_division=0),recall_score(y_test,pred),f1_score(y_test,pred),roc_auc_score(y_test,prob)))
    pd.DataFrame(strategies,columns=["strategy","accuracy","precision","recall","f1","roc_auc"]).to_csv("outputs/imbalance_comparison.csv",index=False)
    # Cost threshold from the plain logistic regression pipeline.
    probs=clean_model.predict_proba(X_test)[:,1]
    threshold_rows=[]
    for t in np.round(np.arange(.10,.701,.05),2):
        pred=probs>=t; tp=int(((pred)&(y_test.to_numpy()==1)).sum()); fp=int(((pred)&(y_test.to_numpy()==0)).sum()); fn=int(((~pred)&(y_test.to_numpy()==1)).sum())
        precision=tp/(tp+fp) if tp+fp else 0; recall=tp/(tp+fn) if tp+fn else 0; f1=2*precision*recall/(precision+recall) if precision+recall else 0
        net=tp*.35*4800-(tp+fp)*500
        threshold_rows.append((t,tp,fp,fn,precision,recall,f1,net))
    th=pd.DataFrame(threshold_rows,columns=["threshold","tp","fp","fn","precision","recall","f1","net_value_inr"])
    th.to_csv("outputs/threshold_table.csv",index=False)
    best=th.sort_values(["net_value_inr","threshold"],ascending=[False,True]).iloc[0]
    fbest=th.sort_values(["f1","threshold"],ascending=[False,True]).iloc[0]
    with open("outputs/chosen_threshold.json","w") as f: json.dump({"threshold":float(best.threshold),"net_value_inr":float(best.net_value_inr),
      "f1_optimal_threshold":float(fbest.threshold),"net_value_at_f1_optimal_inr":float(fbest.net_value_inr)},f,indent=2)
    # coefficients on standardised feature matrix
    coef=clean_model[-1].coef_[0]
    pd.DataFrame({"feature":X.columns,"coefficient":coef}).to_csv("outputs/lr_coefficients.csv",index=False)
    # OOF probabilities; no row is scored by a model trained on that row.
    oof=cross_val_predict(pipe(LogisticRegression(max_iter=1000,random_state=42)),X,y,cv=cv,method="predict_proba")[:,1]
    T=float(best.threshold)
    band=np.where(oof>=T,"High",np.where(oof>=T/2,"Medium","Low"))
    scores=pd.DataFrame({"subscriber_id":df.subscriber_id,"churn_probability":np.round(oof,4),"risk_band":band})
    scores.to_csv("outputs/churn_scores.csv",index=False)
    summary={"oof_roc_auc":float(roc_auc_score(y,oof)),"threshold":T,
      "rows_per_band":{b:int((band==b).sum()) for b in ["High","Medium","Low"]},
      "churn_rate_per_band":{b:float(y[band==b].mean()) for b in ["High","Medium","Low"]}}
    with open("outputs/churn_scores_summary.json","w") as f: json.dump(summary,f,indent=2)
if __name__=="__main__": main()
