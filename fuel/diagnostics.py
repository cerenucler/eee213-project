from common import (np,pd,train,Y,G,out,folds,build,mae,json,seed,base,nums,cats)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.inspection import permutation_importance

locked=json.loads((out/'locked.json').read_text())
winner=locked['winner']
params=locked['settings'][winner]
curves=[]
imp=[]
for i,(t,v) in enumerate(folds):
    groups=np.random.default_rng(seed+i).permutation(np.unique(G[t]))
    for frac in (.2,.4,.6,.8,1.):
        sub=t[np.isin(G[t],groups[:int(frac*len(groups))])]
        pipe=build(winner,params).fit(train.iloc[sub],Y[sub])
        curves.append([i+1,frac,len(sub),mae(Y[sub],pipe.predict(train.iloc[sub])),
                       mae(Y[v],pipe.predict(train.iloc[v]))])
    print('Learning curve fold',i+1,curves[-1])
    pi=permutation_importance(pipe,train.iloc[v],Y[v],scoring='neg_mean_absolute_error',
                              random_state=seed+i,n_repeats=10)
    imp.append(pi.importances_mean)
curve=pd.DataFrame(curves,columns=['fold','fraction','rows','training','validation'])
curve.to_csv(out/'curve_folds.csv',index=False)
mean=curve.groupby('fraction')[['rows','training','validation']].mean()
mean['sd']=curve.groupby('fraction').validation.std()
features=pd.DataFrame(imp,columns=train.columns)
features.to_csv(out/'importance_folds.csv',index=False)
ranking=pd.DataFrame({'increase':features.mean(),'sd':features.std()}).sort_values('increase')
ranking.to_csv(out/'importance.csv')
mean.to_csv(out/'curve.csv')
res=pd.read_csv(out/'predictions.csv')
scores=pd.read_csv(out/'scores.csv').set_index('model')
print(mean,ranking,sep='\n')
print('Residual mean, SD, max abs, overpredictions',res.residual.mean(),res.residual.std(),res.residual.abs().max(),(res.residual<0).sum())
print('Reduction vs dummy (%)',100*(1-scores.loc[winner,'test_mae']/scores.loc['Dummy','test_mae']))
print('Curve reduction (%)',100*(1-mean.validation.iloc[-1]/mean.validation.iloc[0]))
print('Gap',mean.validation.iloc[-1]-mean.training.iloc[-1])
np.testing.assert_allclose(mean.validation.iloc[-1],scores.loc[winner,'cv_mae'])
figs=base/'figures'
figs.mkdir(exist_ok=True)
navy='#193753'
teal='#007d78'
plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False,
                     'axes.edgecolor':'#b7c6cd','text.color':navy,'axes.labelcolor':navy,
                     'xtick.color':navy,'ytick.color':navy})
def plot():
    fig,ax=plt.subplots(figsize=(8,4.2),layout='constrained')
    ax.set_axisbelow(True)
    ax.grid(axis='y',color='#e2eaef')
    return ax
def save(ax,name,x,y=''):
    ax.set(xlabel=x,ylabel=y)
    ax.figure.savefig(figs/(name+'.png'),dpi=150)
    plt.close(ax.figure)
unit=' (L/100 km)'
ax=plot()
ax.hist(Y,bins=42,color=teal,edgecolor='white')
save(ax,'distribution','Combined consumption'+unit,'Training records')
ax=plot()
ax.scatter(train['ENGINE SIZE'],Y,s=7,c=navy,alpha=.12,linewidths=0)
save(ax,'engine','Engine displacement (L)','Combined consumption'+unit)
ax=plot()
idx=np.arange(len(scores))
ax.barh(idx+.19,scores.cv_mae,.36,xerr=scores.sd,label='Grouped CV ± SD',color=navy,capsize=3)
ax.barh(idx-.19,scores.test_mae,.36,label='Held-out test',color=teal)
ax.set_yticks(idx,scores.index)
ax.legend(frameon=False,loc='upper right')
save(ax,'comparison','Mean absolute error'+unit)
ax=plot()
ax.plot(mean.rows,mean.training,'o-',color=navy,label='Training')
ax.plot(mean.rows,mean.validation,'o-',color=teal,label='Validation')
ax.fill_between(mean.rows,mean.validation-mean.sd,mean.validation+mean.sd,color=teal,alpha=.14)
ax.legend(frameon=False)
save(ax,'learning','Mean training records per fold','MAE'+unit)
ax=plot()
ax.scatter(res.predicted,res.residual,s=9,alpha=.23,c=teal,linewidths=0)
ax.axhline(0,c=navy,ls='--')
save(ax,'residual','Predicted consumption'+unit,'Actual − predicted'+unit)
ax=plot()
ax.barh(ranking.index,ranking.increase,xerr=ranking.sd,color=teal,capsize=3)
save(ax,'importance','Increase in validation MAE'+unit)
