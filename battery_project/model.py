import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.inspection import permutation_importance
from pathlib import Path

def run():
    out=Path(__file__).parent; rng=np.random.default_rng(42); rows=[]
    for b in range(40):
        temp=rng.uniform(18,42); life=int(np.clip(1050-15*(temp-25)+rng.normal(0,100),550,1350)); resistance=rng.uniform(.08,.14)
        for c in range(0,life+1,20):
            fraction=c/life; soh=100-20*(.35*fraction+.65*fraction**1.7)
            t=temp+rng.normal(0,1.2); drop=resistance+.24*fraction**1.5+.002*(t-25)+rng.normal(0,.012)
            rows.append([b,c,drop,t,soh,life-c])
    df=pd.DataFrame(rows,columns=['battery_id','cycles','voltage_drop','temperature','soh','rul']); df.to_csv(out/'data.csv',index=False)
    X=df[['cycles','voltage_drop','temperature']]; y=df[['soh','rul']]; tr,te=next(GroupShuffleSplit(n_splits=1,test_size=.25,random_state=42).split(X,y,df.battery_id)); results=[]; preds={}
    for name,model in [('Linear Regression',LinearRegression()),('Random Forest',RandomForestRegressor(n_estimators=150,max_depth=8,min_samples_leaf=4,random_state=42))]:
        model.fit(X.iloc[tr],y.iloc[tr]); p=model.predict(X.iloc[te]); preds[name]=p
        for j,target in enumerate(y.columns):
            a=y.iloc[te,j]; results.append([name,target,mean_absolute_error(a,p[:,j]),mean_squared_error(a,p[:,j])**.5,r2_score(a,p[:,j])])
    metrics=pd.DataFrame(results,columns=['model','target','MAE','RMSE','R2']); metrics.to_csv(out/'metrics.csv',index=False)
    plt.style.use('default')
    def save(name):
        plt.tight_layout(); plt.savefig(out/name,dpi=160); plt.close()
    plt.figure(figsize=(7,3)); plt.hist(df.soh,bins=20); plt.xlabel('SOH (%)'); plt.ylabel('Records'); save('distribution.png')
    plt.figure(figsize=(6,4)); corr=df.drop(columns='battery_id').corr(); plt.imshow(corr,vmin=-1,vmax=1,cmap='coolwarm'); plt.xticks(range(5),corr.columns,rotation=35,ha='right'); plt.yticks(range(5),corr.columns); plt.colorbar(); save('correlation.png')
    for j,target in enumerate(y.columns):
        plt.figure(figsize=(7,3.3)); a=y.iloc[te,j];
        for name,p in preds.items(): plt.scatter(a,p[:,j],s=9,alpha=.45,label=name)
        plt.plot([a.min(),a.max()],[a.min(),a.max()],'k--'); plt.xlabel('Reference '+target); plt.ylabel('Predicted '+target); plt.legend(); save(target+'.png')
    imp=permutation_importance(model,X.iloc[te],y.iloc[te],scoring='r2',n_repeats=5,random_state=42); plt.figure(figsize=(7,2.7)); plt.barh(X.columns,imp.importances_mean,xerr=imp.importances_std); plt.xlabel('Decrease in mean R²'); save('importance.png')
    sizes=[]
    for n in [5,10,20,30]:
        ids=df.iloc[tr].battery_id.unique()[:n]; ix=tr[df.iloc[tr].battery_id.isin(ids)]; m=RandomForestRegressor(n_estimators=150,max_depth=8,min_samples_leaf=4,random_state=42).fit(X.iloc[ix],y.iloc[ix]); sizes.append([n,m.score(X.iloc[ix],y.iloc[ix]),m.score(X.iloc[te],y.iloc[te])])
    plt.figure(figsize=(7,3)); s=np.array(sizes); plt.plot(s[:,0],s[:,1],'-o',label='Training'); plt.plot(s[:,0],s[:,2],'-o',label='Held-out'); plt.xlabel('Training batteries'); plt.ylabel('Mean R²'); plt.legend(); save('learning.png')
    err=abs(preds['Random Forest'][:,0]-y.iloc[te,0].to_numpy()); examples=df.iloc[te[[err.argmin(),err.argmax()]]].copy(); examples['pred_soh']=preds['Random Forest'][[err.argmin(),err.argmax()],0]; examples.to_csv(out/'examples.csv',index=False)
    print(len(df),len(tr),len(te)); print(metrics); print(examples)
if __name__=='__main__': run()
