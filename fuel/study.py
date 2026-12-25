from common import (np,pd,train,Y,g,d,a,b,X,y,out,folds,models,build,predict,mae,r2_score,json)
best={}
rows=[]
for name,options in models.items():
    for params in options:
        scores=[]
        for t,v in folds:
            pipe=build(name,params).fit(train.iloc[t],Y[t])
            pred=predict(pipe,train.iloc[v])
            scores.append((mae(Y[v],pred),r2_score(Y[v],pred)))
        err,r=np.array(scores).T
        row=dict(model=name,settings=json.dumps(params),cv_mae=err.mean(),sd=err.std(ddof=1),cv_r2=r.mean(),**{'fold'+str(i+1):x for i,x in enumerate(err)})
        rows.append(row)
        print(name,params,row['cv_mae'])
        if name not in best or row['cv_mae']<best[name]['cv_mae']:
            best[name]=row.copy()
pd.DataFrame(rows).to_csv(out/'search.csv',index=False)
winner=min(models,key=lambda n:best[n]['cv_mae'])
print('Locked by CV',winner)
(out/'locked.json').write_text(json.dumps({'winner':winner,'settings':{n:json.loads(z['settings']) for n,z in best.items()}},indent=2)+'\n')
for n,z in best.items():
    pipe=build(n,json.loads(z['settings'])).fit(train,Y)
    z['training_mae']=mae(Y,pipe.predict(train))
    pred=predict(pipe,X.iloc[b])
    z.update(test_mae=mae(y[b],pred),test_r2=r2_score(y[b],pred))
    if n==winner:
        pd.DataFrame(dict(source_line=d.index[b]+2,actual=y[b],predicted=pred,residual=y[b]-pred,engine=X.iloc[b]['ENGINE SIZE'].values)).to_csv(out/'predictions.csv',index=False)
results=pd.DataFrame(best.values())
results.to_csv(out/'scores.csv',index=False)
print(results.to_string(index=False))
