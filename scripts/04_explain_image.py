"""End-to-end demo of de Sousa Ribeiro & Leite (AAAI-21) on ONE image:
  image -> main network (TypeX yes/no) -> mapping networks (ontology concepts from the
  main network's activations) -> ABox -> HermiT -> minimal justification of the output.

Usage: python scripts/04_explain_image.py <image.png | sample name e.g. 0123456> [NNA NNB NNC]
Writes results/explanations/<name>.json and prints a report.
"""
import os, sys, json, csv, time, numpy as np
ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT,'scripts')); sys.path.insert(0, os.path.join(ROOT,'ontology'))
import tf_keras
import keras as keras3
from PIL import Image
from owlready2 import Not
from xtrains_models import load_main_network
from xtrains_axioms import one_justification, AXIOMS

RES=os.path.join(ROOT,'results'); MODELS=os.path.join(ROOT,'xtrains_dataset_repo','trained_models')
MAIN={'NNA':('Type_A_0.9935_t20000_v5000.hdf5','TypeA'),'NNB':('Type_B_0.9860_t20000_v5000.hdf5','TypeB'),'NNC':('Type_C_0.9875_t20000_v5000.hdf5','TypeC')}
# the four relevant concepts per network, as used for the paper's justification experiment (Sec. 4.4 / 5)
CONCEPTS={'NNA':['FreightWagon','WarTrain','EmptyTrain','ReinforcedCar'],
          'NNB':['FreightWagon','PassengerTrain','LongTrain','FreightTrain'],
          'NNC':['FreightWagon','RuralTrain','MixedTrain','LongWagon']}
ROLE={'FreightWagon':'∃has.FreightWagon','ReinforcedCar':'∃has.ReinforcedCar','LongWagon':'∃has.LongWagon'}  # role-based concepts
def pretty(c): return ROLE.get(c,c)

def assertion(col, positive):
    """ABox unit for a concept detection: (label, fn(C, has, ind))."""
    if col in ROLE:
        expr=lambda C,h: h.some(C[col])
    else:
        expr=lambda C,h: C[col]
    label=f"{'' if positive else '¬'}{pretty(col)}(i)"
    return (label, (lambda C,h,i: i.is_a.append(expr(C,h) if positive else Not(expr(C,h)))))

def best_reps():
    """For each (network, concept) pick the repetition with the highest validation accuracy."""
    best={}
    for r in csv.DictReader(open(os.path.join(RES,'stage2_fig3_mapping_accuracy.csv'))):
        k=(r['network'],r['concept']); v=float(r['val_acc'])
        if k not in best or v>best[k][1]: best[k]=(int(r['rep']),v,r['arch'],float(r['test_acc']))
    return best

DEMO=os.path.join(ROOT,'demo_models')
def explain_image(path, nets=('NNA','NNB','NNC'), out_dir=None, log=print):
    """Run the whole pipeline on one image. Returns the report dict; writes <out_dir>/<name>.json."""
    print=log
    name=os.path.splitext(os.path.basename(path))[0]
    use_demo=os.path.exists(os.path.join(DEMO,'manifest.json'))
    manifest=json.load(open(os.path.join(DEMO,'manifest.json'))) if use_demo else None
    x=np.asarray(Image.open(path).convert('RGB'),dtype=np.float32)[None]/255.0
    truth=None
    for r in csv.DictReader(open(os.path.join(ROOT,'data','sample50k','selected.csv'))):
        if r['name']==name: truth=r; break
    reps=None if use_demo else best_reps(); report={'image':path,'networks':{}}
    print(f"\n=== {path} ===")
    if truth: print("dataset labels:", {k:truth[k] for k in ['TypeA','TypeB','TypeC']})
    for tag in nets:
        fname,label=MAIN[tag]; t0=time.time()
        model=load_main_network(os.path.join(MODELS,fname))
        fi=next(i for i,l in enumerate(model.layers) if isinstance(l, tf_keras.layers.Flatten))
        taps=[model.layers[fi]]+[l for l in model.layers[fi+1:] if isinstance(l, tf_keras.layers.BatchNormalization)]
        feat=tf_keras.Model(model.inputs,[l.output for l in taps]+[model.output])
        outs=feat.predict(x,verbose=0); p=float(outs[-1].ravel()[0]); pos=p>0.5
        act=np.concatenate([o.reshape(1,-1) for o in outs[:-1]],axis=1).astype(np.float32)
        st=np.load(os.path.join(DEMO if use_demo else os.path.join(RES,'mapping_networks'),tag,'feature_standardisation.npz'))
        act=(act-st['mean'])/st['std']
        print(f"\n[{tag}] main network: {label} = {'YES' if pos else 'no'}  (p={p:.3f})")
        abox=[]; dets={}
        for col in CONCEPTS[tag]:
            if use_demo:
                mi=manifest['networks'][tag]['concepts'][col]; rep,arch,tacc=mi['rep'],mi['arch'],mi['test_acc']
                m=keras3.models.load_model(os.path.join(DEMO,mi['file']))
            else:
                rep,vacc,arch,tacc=reps[(tag,col)]
                m=keras3.models.load_model(os.path.join(RES,'mapping_networks',tag,col,f'rep{rep}_{arch}.keras'))
            q=float(m.predict(act,verbose=0).ravel()[0]); det=q>0.5
            dets[col]={'prob':round(q,3),'detected':bool(det),'mapping_net':f'rep{rep}_{arch} (test acc {tacc:.3f})','dataset_label':(truth[col] if truth else None)}
            flag='' if truth is None else ('  ✓' if str(int(det))==truth[col] else '  ✗ (label says %s)'%truth[col])
            print(f"   mapping {pretty(col):22s} {'detected' if det else 'absent  '}  p={q:.3f}  [{arch}, rep {rep}]{flag}")
            abox.append(assertion(col, det))
        print(f"   ABox: {{ {', '.join(a[0] for a in abox)} }}")
        target=label; neg=not pos
        print(f"   seeking justification for {'¬' if neg else ''}{target}(i) ...", flush=True)
        j,n=one_justification(abox, target, negated=neg, log=lambda s: print('  ',s))
        if j is None: print(f"   NO justification: the extracted concepts do not entail {'¬' if neg else ''}{target}(i)  ({n} reasoner calls)")
        elif j=='INCONSISTENT': print("   extracted concepts are inconsistent with the ontology")
        else:
            print(f"   JUSTIFICATION ({n} reasoner calls, {time.time()-t0:.0f}s):")
            for a in j: print("      ", a)
        report['networks'][tag]={'output':label,'positive':bool(pos),'prob':round(p,3),'concepts':dets,'abox':[a[0] for a in abox],
                                 'target':('¬' if neg else '')+target,'justification':j,'reasoner_calls':n}
    out_dir=out_dir or os.path.join(RES,'explanations'); os.makedirs(out_dir,exist_ok=True)
    out=os.path.join(out_dir,name+'.json'); json.dump(report,open(out,'w'),indent=1,ensure_ascii=False); print("\nsaved", out)
    return report

def main():
    arg=sys.argv[1]; nets=sys.argv[2:] or ['NNA','NNB','NNC']
    path=arg if os.path.exists(arg) else os.path.join(ROOT,'data','sample50k','images',arg+'.png')
    explain_image(path, nets)
if __name__=='__main__': main()
