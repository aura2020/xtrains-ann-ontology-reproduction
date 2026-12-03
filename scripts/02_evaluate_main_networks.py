"""Stage 1: load the three pre-trained main networks (NNA/NNB/NNC), evaluate them on the
50k sample, and cache the activations that the mapping networks will consume.

Activations follow the paper (Sec. 4): "all activations fed to and produced in the dense
part of the main network ... extracted from the batch normalization layers", i.e. the
Flatten output (what is fed to the dense part) concatenated with the output of every
BatchNormalization layer in the dense head.

Outputs (in results/):
  stage1_main_network_accuracy.csv   accuracy of each model on all 50k and on a balanced 10k test draw
  activations_NN{A,B,C}.npy          float16 [50000, n_features]
  activation_feature_layout.json     which slice of the vector comes from which layer
  sample_index.csv                   row order (image name) used for the activation arrays
"""
import os, sys, json, time, csv, numpy as np
ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT,'scripts'))
import tf_keras as keras
from xtrains_models import load_main_network
from PIL import Image

IMG=os.path.join(ROOT,'data','sample50k','images'); RES=os.path.join(ROOT,'results'); os.makedirs(RES, exist_ok=True)
MODELS={'NNA':('Type_A_0.9935_t20000_v5000.hdf5','TypeA'),'NNB':('Type_B_0.9860_t20000_v5000.hdf5','TypeB'),'NNC':('Type_C_0.9875_t20000_v5000.hdf5','TypeC')}
rows=list(csv.DictReader(open(os.path.join(ROOT,'data','sample50k','selected.csv'))))
rows=[r for r in rows if os.path.exists(os.path.join(IMG, r['name']+'.png'))]
print("images available:", len(rows))
with open(os.path.join(RES,'sample_index.csv'),'w') as f:
    f.write('row,name\n'); f.writelines(f"{i},{r['name']}\n" for i,r in enumerate(rows))

def load_images(names, scale):
    X=np.empty((len(names),152,152,3), dtype=np.float32)
    for i,n in enumerate(names):
        X[i]=np.asarray(Image.open(os.path.join(IMG,n+'.png')).convert('RGB'), dtype=np.float32)
    return X/255.0 if scale else X

def batches(names, bs, scale):
    for i in range(0,len(names),bs): yield load_images(names[i:i+bs], scale)

summary=[]
for tag,(fname,label) in MODELS.items():
    t0=time.time()
    model=load_main_network(os.path.join(ROOT,'xtrains_dataset_repo','trained_models',fname))
    y=np.array([int(r[label]) for r in rows])
    # --- decide preprocessing on a 1 000-image probe: raw [0,255] vs scaled [0,1]
    probe=[r['name'] for r in rows[:1000]]
    acc={}
    for scale in (True, False):
        p=model.predict(load_images(probe, scale), batch_size=250, verbose=0).ravel()
        acc[scale]=float(((p>0.5).astype(int)==y[:1000]).mean())
    scale=max(acc, key=acc.get)
    print(f"{tag}: probe accuracy scaled={acc[True]:.4f} raw={acc[False]:.4f} -> using {'[0,1]' if scale else '[0,255]'}")
    # --- feature extractor: flatten output + every BatchNorm after Flatten
    layers=model.layers; fi=next(i for i,l in enumerate(layers) if isinstance(l, keras.layers.Flatten))
    taps=[layers[fi]]+[l for l in layers[fi+1:] if isinstance(l, keras.layers.BatchNormalization)]
    feat=keras.Model(model.inputs, [l.output for l in taps]+[model.output])
    layout=[]; off=0
    for l in taps:
        n=int(np.prod(l.output.shape[1:])); layout.append({'layer':l.name,'start':off,'end':off+n}); off+=n
    names=[r['name'] for r in rows]; A=np.empty((len(names),off), dtype=np.float16); P=np.empty(len(names), dtype=np.float32)
    i=0
    for X in batches(names, 500, scale):
        outs=feat.predict(X, batch_size=250, verbose=0)
        A[i:i+len(X)]=np.concatenate([o.reshape(len(X),-1) for o in outs[:-1]],axis=1).astype(np.float16)
        P[i:i+len(X)]=outs[-1].ravel(); i+=len(X)
        if i%10000==0: print(f"  {tag}: {i}/{len(names)}", flush=True)
    pred=(P>0.5).astype(int); acc_all=float((pred==y).mean())
    # balanced 10k test draw (5k pos / 5k neg), seed 0
    rng=np.random.default_rng(0); pos=np.where(y==1)[0]; neg=np.where(y==0)[0]
    te=np.concatenate([rng.choice(pos,5000,replace=False), rng.choice(neg,5000,replace=False)])
    acc_bal=float((pred[te]==y[te]).mean())
    np.save(os.path.join(RES,f'activations_{tag}.npy'), A); np.save(os.path.join(RES,f'predictions_{tag}.npy'), P)
    json.dump({'model':fname,'scale_to_unit':bool(scale),'n_features':off,'layout':layout}, open(os.path.join(RES,f'activation_feature_layout_{tag}.json'),'w'), indent=1)
    summary.append({'network':tag,'label':label,'model_file':fname,'paper_test_acc':{'NNA':0.9935,'NNB':0.9860,'NNC':0.9875}[tag],
                    'acc_all_50k':round(acc_all,4),'acc_balanced_10k':round(acc_bal,4),'n_features':off,'minutes':round((time.time()-t0)/60,1)})
    print(summary[-1], flush=True)
with open(os.path.join(RES,'stage1_main_network_accuracy.csv'),'w',newline='') as f:
    w=csv.DictWriter(f, fieldnames=list(summary[0].keys())); w.writeheader(); w.writerows(summary)
print("stage 1 done")
