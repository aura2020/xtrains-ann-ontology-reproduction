"""Stage 2: reproduce Figure 3 of de Sousa Ribeiro & Leite (AAAI-21).

For each main network (NNA, NNB, NNC) and each of the 11 concepts, train a mapping network
on the cached activations: 800 train / 200 val / 1 000 test, balanced, 20 repetitions with
different draws. Two architectures (single sigmoid neuron; 10-5-1 ReLU MLP), Adam lr 1e-3,
binary cross-entropy, early stopping patience 15; the validation set picks the architecture.

Outputs (results/): stage2_fig3_mapping_accuracy.csv (per run), stage2_fig3_summary.csv
(mean/std per network x concept, with relevance flag), stage2_fig3.png (bar chart), and the
trained mapping networks themselves in results/mapping_networks/<NN>/<concept>/rep<r>_<arch>.keras
together with feature_standardisation.npz (the mean/std applied to the activations) and
split_indices.npz (train/val/test rows of sample_index.csv for every run).
"""
import os, sys, csv, json, time, numpy as np
ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import tensorflow as tf, keras
RES=os.path.join(ROOT,'results')
CONCEPTS=[('a','FreightWagon','∃has.FreightWagon'),('b','WarTrain','WarTrain'),('c','EmptyTrain','EmptyTrain'),
          ('d','ReinforcedCar','∃has.ReinforcedCar'),('e','PassengerTrain','PassengerTrain'),('f','LongTrain','LongTrain'),
          ('g','FreightTrain','FreightTrain'),('h','LongWagon','∃has.LongWagon'),('i','RuralTrain','RuralTrain'),
          ('j','MixedTrain','MixedTrain'),('k','OpenRoofCar','∃has.OpenRoofCar')]
# relevance per the paper's definition, applied to the ontology (Fig. 2): which concepts can
# change the entailment of TypeA / TypeB / TypeC
RELEVANT={'NNA':{'WarTrain','EmptyTrain','ReinforcedCar','FreightWagon'},
          'NNB':{'PassengerTrain','LongTrain','FreightTrain','LongWagon','FreightWagon'},
          'NNC':{'RuralTrain','MixedTrain','LongWagon','FreightWagon'}}
REPS=int(os.environ.get('REPS',20)); NTR,NVA,NTE=800,200,1000
idx=[r['name'] for r in csv.DictReader(open(os.path.join(RES,'sample_index.csv')))]
lab={r['name']:r for r in csv.DictReader(open(os.path.join(ROOT,'data','sample50k','selected.csv')))}

def make(kind, d):
    m=keras.Sequential([keras.Input((d,))]+([keras.layers.Dense(10,activation='relu'),keras.layers.Dense(5,activation='relu')] if kind=='mlp' else [])+[keras.layers.Dense(1,activation='sigmoid')])
    m.compile(optimizer=keras.optimizers.Adam(1e-3), loss='binary_crossentropy', metrics=['accuracy']); return m
def balanced(rng, y, n, exclude):
    pos=np.setdiff1d(np.where(y==1)[0], exclude); neg=np.setdiff1d(np.where(y==0)[0], exclude)
    return np.concatenate([rng.choice(pos,n//2,replace=False), rng.choice(neg,n//2,replace=False)])

out=open(os.path.join(RES,'stage2_fig3_mapping_accuracy.csv'),'w',newline='')
w=csv.writer(out); w.writerow(['network','concept','rep','arch','val_acc','test_acc']); 
for tag in ['NNA','NNB','NNC']:
    A=np.load(os.path.join(RES,f'activations_{tag}.npy')).astype(np.float32)
    mu=A.mean(0); sd=A.std(0)+1e-6  # standardise features (fit on all; harmless for a probe)
    A=(A-mu)/sd
    os.makedirs(os.path.join(RES,'mapping_networks',tag), exist_ok=True)
    np.savez(os.path.join(RES,'mapping_networks',tag,'feature_standardisation.npz'), mean=mu, std=sd)
    for key,col,pretty in CONCEPTS:
        y=np.array([int(lab[n][col]) for n in idx]); t0=time.time(); accs=[]
        for rep in range(REPS):
            rng=np.random.default_rng(1000*rep+hash(col)%1000)
            te=balanced(rng,y,NTE,np.array([],int)); va=balanced(rng,y,NVA,te); tr=balanced(rng,y,NTR,np.concatenate([te,va]))
            best=None
            for kind in ['single','mlp']:
                keras.utils.set_random_seed(rep)
                m=make(kind, A.shape[1])
                m.fit(A[tr],y[tr],validation_data=(A[va],y[va]),epochs=300,batch_size=32,verbose=0,
                      callbacks=[keras.callbacks.EarlyStopping(patience=15,restore_best_weights=True)])
                vacc=m.evaluate(A[va],y[va],verbose=0)[1]; tacc=m.evaluate(A[te],y[te],verbose=0)[1]
                if best is None or vacc>best[1]: best=(kind,vacc,tacc); best_model=m
            w.writerow([tag,col,rep,*best]); out.flush(); accs.append(best[2])
            d=os.path.join(RES,'mapping_networks',tag,col); os.makedirs(d, exist_ok=True)
            best_model.save(os.path.join(d,f'rep{rep}_{best[0]}.keras'))
            np.savez(os.path.join(d,f'rep{rep}_split.npz'), train=tr, val=va, test=te)
        print(f"{tag} {pretty:22s} test acc {np.mean(accs):.4f} ± {np.std(accs):.4f}  ({(time.time()-t0)/60:.1f} min)", flush=True)
out.close()

# ---- summary + figure
import pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
df=pd.read_csv(os.path.join(RES,'stage2_fig3_mapping_accuracy.csv'))
s=df.groupby(['network','concept']).test_acc.agg(['mean','std','count']).reset_index()
s['relevant']=[c in RELEVANT[n] for n,c in zip(s.network,s.concept)]
order={c:i for i,(k,c,p) in enumerate(CONCEPTS)}; s['order']=s.concept.map(order); s=s.sort_values(['network','order'])
s.to_csv(os.path.join(RES,'stage2_fig3_summary.csv'),index=False)
fig,axes=plt.subplots(1,3,figsize=(13,3.6),sharey=True)
for ax,tag in zip(axes,['NNA','NNB','NNC']):
    d=s[s.network==tag]
    ax.bar(range(11), d['mean'], yerr=d['std'], color=['#1f77b4' if r else '#aec7e8' for r in d.relevant], capsize=2)
    ax.set_xticks(range(11)); ax.set_xticklabels([k for k,_,_ in CONCEPTS]); ax.set_ylim(0.5,1.0); ax.set_title(tag)
axes[0].set_ylabel('Accuracy'); fig.suptitle('Mapping-network accuracy per concept (dark = relevant to the network). Reproduction of Fig. 3.')
fig.text(0.5,-0.08,'  '.join(f"{k}: {p}" for k,_,p in CONCEPTS), ha='center', fontsize=7)
fig.tight_layout(); fig.savefig(os.path.join(RES,'stage2_fig3.png'),dpi=150,bbox_inches='tight')
print(s.to_string(index=False)); print("stage 2 done")
