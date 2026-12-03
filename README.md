# Reproducing de Sousa Ribeiro & Leite (AAAI-21)

**Paper:** Manuel de Sousa Ribeiro, João Leite. *Aligning Artificial Neural Networks and
Ontologies towards Explainable AI.* AAAI-21, pp. 4932–4940. https://doi.org/10.1609/aaai.v35i6.16626

**Goal of this folder:** inventory everything needed to reproduce the paper, record what is
missing, and give a reproduction plan plus extension ideas. Assembled 2026-12-03.

**Status:** Figure 3 (concept extraction with mapping networks) is reproduced (§11) and the
full image → classification → concepts → justification pipeline runs on single images (§12,
notebook in `notebooks/explain_image.ipynb`). Repo: https://github.com/aura2020/xtrains-ann-ontology-reproduction

**Quick start (demo only, no dataset needed):**
```bash
python3.11 -m venv .venv && .venv/bin/pip install tensorflow tf-keras owlready2 h5py pillow numpy pandas matplotlib
.venv/bin/python scripts/04_explain_image.py xtrains_dataset_repo/image_samples/0000532.png   # needs Java for HermiT
```
Or open `notebooks/explain_image.ipynb` in Colab / Jupyter and upload an image.
Large regenerable files (50k images, cached activations, all 660 mapping networks) are not
in git: `scripts/01` re-fetches the images, `scripts/02`–`03` rebuild the rest, and the 660
models are attached to the GitHub release `v0.1`. `demo_models/` holds the 12 the demo uses.

---

## 1. What the paper does (one paragraph)

Three CNNs ("main networks" NNA/NNB/NNC) are trained on XTRAINS images to predict the
binary labels TypeA/TypeB/TypeC. Small classifiers ("mapping networks") are then trained on
the main networks' internal activations to predict ontology concepts (e.g. `LongTrain`,
`∃has.FreightWagon`). Five experiments: (4.1) relevant vs non-relevant concepts, (4.2) cost
vs training a CNN from pixels, (4.3) occlusion maps to check meaning, (4.4) "Input Reduce"
feature-selection to find which neurons carry a concept, (5) feed the extracted concepts as
an ABox to the ontology and compute minimal justifications (axiom pinpointing, Horridge 2011)
for the network's output.

## 2. Folder layout

```
reproduce_ribeiro_leite_2021/
├── README.md                      <- this file
├── papers/                        <- the paper + follow-ups (all downloaded)
├── slides/                        <- Leite's 2022 seminar slides (PDF) + SlidesLive manifest
├── xtrains_dataset_repo/          <- git clone of bitbucket.org/xtrains/dataset
├── data/xtrains_v1.1_subset/      <- 5 000-image official subset (161 MB zip, unzipped)
├── data/trains_full_labels.csv.gz <- labels for all 500k images (pulled alone from the zip)
├── data/sample50k/                <- our 50k balanced sample: selected.csv + images/ (1.6 GB)
├── scripts/                       <- 01 fetch sample, 02 Stage 1, 03 Stage 2, 04 explain one image (§10, §12)
├── notebooks/explain_image.ipynb  <- upload an image → classification, concepts, justification (Colab-ready)
├── demo_models/                   <- the 12 best-validation mapping networks + standardisation used by the demo
├── results/                       <- accuracies, Fig. 3, explanations (activations + all 660 models are git-ignored)
├── ontology/                      <- OWL transcription of the XTRAINS ontology (mine, see §5)
├── notes/extracted_text/          <- plain-text dumps of the PDFs for grepping
├── .venv/                         <- Python 3.11 + TF 2.22 (CPU) + tf-keras + Keras 3, used by scripts/
└── .venv_tools/                   <- throwaway venv (pypdf, owlready2) used to build this
```

## 3. Resources found

### 3.1 Papers (in `papers/`)
| File | What it is |
|---|---|
| `deSousaRibeiro_Leite_2021_AAAI_Aligning_ANNs_and_Ontologies.pdf` | The target paper (from Leite's homepage; the AAAI OJS page is behind bot protection). |
| `xtrains_site_copy.pdf` | XTRAINS dataset report (arXiv:2012.12115), same as `../papers/Ribeiro_2020_...pdf`. |
| `Ferreira_2022_KR_Looking_Inside_the_BlackBox_Logic_Explanations.pdf` | KR-22 follow-up: induce the ontology instead of assuming it (DL-Learner / CELOE). |
| `deSousaRibeiro_Leite_2023_On_Modifying_a_Neural_Networks_Perception.pdf` | arXiv 2303.02655: counterfactual manipulation of concepts via mapping networks (XTRAINS + ImageNet). |
| `deSousaRibeiro_CEUR_Vol4061_On_Modifying_the_Perception_of_a_NN.pdf` | Extended workshop version of the above. |
| `deSousaRibeiro_2024_ECAI_DC_Symbolic_Interpretations_of_ANNs.pdf` | Doctoral-consortium abstract summarising the thesis programme. |

### 3.2 Code and models: `xtrains_dataset_repo/` (bitbucket.org/xtrains/dataset)
Single commit (2022-04-28). Contents:
- `dataset_generator.py`, `train_renderer.py`, `utils.py`: the full image generator and the
  label logic (`is_type_a_train`, `is_war_train`, …). Every one of the 48 CSV columns is
  computed here, so the concept labels are fully reproducible.
- `requirements.txt`: `python=3.7|3.8`, `scikit-image=0.16` (conda).
- `trained_models/`: three Keras `.hdf5` models, `Type_A_0.9935`, `Type_B_0.9860`,
  `Type_C_0.9875` (test accuracies), each trained on 20 000 / validated on 5 000 images.
  `bit.ly/XTrainsModels` in the KR-22 paper redirects to this same folder.
- `image_samples/`: 8 PNGs.

**Not in the repo:** mapping-network code, Input Reduce, occlusion code, justification code,
and the ontology as an OWL file. These must be re-implemented (see §6).

### 3.3 Data (`data/`)
Hosted at https://xtrains.di.fct.unl.pt/ (plain Apache index):
| File | Size | Status |
|---|---|---|
| `xtrains_dataset.zip` | 16 GB, 500 000 images | **not downloaded** (decide if you need it; the paper uses 25k train + 10k test per network) |
| `xtrains_v1.1_subset.zip` | 161 MB, 5 000 images | downloaded and unzipped |
| `xtrains.pdf` | dataset report | downloaded |

Subset layout: `images/{0..4}/0000.png … 0999.png` (152×152 RGB), `csv/labels.csv` (5 000 rows,
48 columns: name, TypeA/B/C, 36 further binary concept flags, 8 numeric attributes), and
`config/configs*.pickle` (per-image generator configs, needed for bounding boxes via
`TrainRenderer.draw_position_boxes`). I did not open the pickles (untrusted pickle).

**Structure of the full 16 GB zip** (read remotely from its central directory, listing in
`notes/full_dataset_zip_listing.txt.gz`): one flat folder, no train/test split.
`xtrains_dataset/images/0000000.png … 0499999.png` (500 000 files), `trains.csv` (60 MB,
all labels, saved here as `data/trains_full_labels.csv.gz`) and `configs.pickle` (1.3 GB).
Label prevalence is uniform across file order (TypeA 17.5 %, TypeB 51.7 %, TypeC 14.6 % in
every 100k block), and the v1.1 subset's folders 0–4 are plain chunks, not splits. The paper
draws its own balanced samples per run, so you must build your own splits from the CSV.
The zip server supports range requests, so individual images can be pulled by offset
without downloading the whole archive.

Regenerating the dataset from scratch additionally needs the **McGill Calibrated Colour
Image Database, "Landscapes" category** (http://tabby.vision.mcgill.ca/) placed in
`../mc_gill_calibrated_colour_image_database/`.

### 3.4 Slides
- **SlidesLive 38948822** (AAAI-21 talk, 17:38, 4 Feb 2021): all 39 slides captured
  through the browser as `slides/slideslive_aaai21_talk/slide_01.png … slide_39.png`
  (screenshots of the slide panel; the slide counter pill overlaps the bottom of each).
  Content is the paper, nothing more: motivation (1–7), ontologies (8), the method figure
  built up step by step (9–15), XTRAINS and the Type A/B/C definitions (16–18), the five
  experiments with the paper's Fig. 3, Fig. 4, occlusion maps and Input Reduce bullets
  (19–37), conclusions (38). The only external link on any slide is
  `bitbucket.org/xtrains/dataset` (slide 17). No code, OWL, or extra concept material.
  Slide 38 lists future work: handling incomplete/inaccurate ontologies, and detecting
  learned biases in the main network. Manifest: `slides/slideslive_38948822_slides.json`.
- **`slides/Leite_2022-06-09_ImperialXAISeminar.pdf`** (36 slides, Imperial XAI seminar):
  covers the AAAI-21 material slide-for-slide (ontology, the five experiments, Table 1,
  Table 2) plus the KR-22 induction work. Only external link on the slides:
  `bitbucket.org/xtrains/dataset`. Text dump in `notes/extracted_text/`.

## 4. Experimental details recovered from the paper (for re-implementation)

**Main networks** (confirmed from the `.hdf5` configs):
- Input 152×152×3. Conv blocks: 32,32 | pool | 64 | pool | 64 | pool | 128 | pool | 128 | pool,
  each conv 3×3 "same" + ReLU + BatchNorm, dropout 0.2 after blocks; Flatten; dense head
  NNA = 64-32-16-1, NNB = 64-32-1, NNC = 128-64-32-16-1, each Dense + (Leaky)ReLU + BatchNorm,
  sigmoid output. Adam lr 0.001, binary cross-entropy, early stopping patience 30.
- Paper: 25 000 balanced training images, ~99 % on 10 000 test images.

**Mapping networks:** input = activations "fed to and produced in the dense part", taken at
the BatchNorm layers. Two architectures: single sigmoid neuron, or 10-5-1 MLP (ReLU, sigmoid).
Adam lr 0.001, BCE, early stopping patience 15. 800 train / 200 val / 1 000 test, 20 repeats
with different balanced samples. 11 concepts: ∃has.FreightWagon, WarTrain, EmptyTrain,
∃has.ReinforcedCar, PassengerTrain, LongTrain, FreightTrain, ∃has.LongWagon, RuralTrain,
MixedTrain, ∃has.OpenRoofCar. All are columns of `labels.csv`.

**Input Reduce:** pseudocode is Figure 6 of the paper; ranker = Input Perturbation Feature
Importance (Heaton et al. 2017), patience 8, remove 20 % per step.

**Justifications:** DL axiom pinpointing (Horridge 2011); 1 000 images per mapping-network set.

**Discrepancy to be aware of:** Table 1 reports 10 480 / 10 464 / 10 608 input features for
NNA/NNB/NNC. The dense-layer totals (112 / 96 / 240) match the repo models exactly, which
implies a flatten of 10 368 = 9×9×128, i.e. four pooling stages. The repo models have five
pooling stages (4×4×128 = 2 048). So the published models are a later retraining
(`t20000_v5000`) and will not give identical feature counts; retrain your own if you want to
match Table 1, or accept the difference.

## 5. The ontology (`ontology/`)

No OWL file was ever published. I transcribed the 26 axioms from Fig. 6 of the dataset
report into:
- `xtrains_ontology.ofn`: OWL 2 functional syntax (open in Protégé / OWL API / DL-Learner).
- `build_xtrains_ontology.py`: builds the same ontology with owlready2 and saves
  `xtrains_ontology.owl` (RDF/XML).

Sanity check passed with HermiT (Java 21 present on this machine): asserting
`LongTrain(i1)`, `FreightTrain(i1)`, `¬PassengerTrain(i1)` entails `TypeB(i1)` via
`LongFreightTrain`, which is exactly the Figure 7 example in the paper.

Note the dataset labels are computed closed-world in `dataset_generator.py` (e.g. LongTrain =
≥3 wagons or ≥2 long wagons), while OWL reasoning is open-world; the paper sidesteps this by
asserting the extracted train-level concepts (and their negations) directly in the ABox.

## 6. What you need to install / build

| Need | Status |
|---|---|
| Python 3.8 + TensorFlow 2.x / Keras (to load the `.hdf5` models) | not installed here; machine has Python 3.11/3.14/3.15, no TF |
| scikit-image 0.16, numpy, scipy (generator only) | not installed |
| Java (HermiT / OWL API / Protégé / DL-Learner) | OpenJDK 21 present |
| owlready2 (bundles HermiT) | in `.venv_tools` |
| Justification extraction: OWL API `owlexplanation` (Java) or Protégé explanation plugin; or a small hitting-set implementation over this 26-axiom ontology | to write |
| Mapping networks, occlusion, Input Reduce | to write (all simple; specs in §4) |
| GPU | optional; 25k 152×152 images with this CNN trains in minutes on GPU, an hour-ish on CPU |

## 7. Suggested reproduction order
1. Set up a TF 2 environment, load the three `.hdf5` models, run them on the 5 000-image
   subset and confirm ~99 % on TypeA/B/C.
2. Hook the BatchNorm outputs of the dense head (plus the Flatten output) to dump activations.
3. Train mapping networks for the 11 concepts (Fig. 3). Expect relevant concepts ≳ 0.95.
4. Occlusion maps (Fig. 5) and Input Reduce (Table 1).
5. Build ABoxes from mapping-network outputs, compute justifications with the ontology in
   `ontology/`, and tally against Table 2.
6. If you need the full-scale numbers, download the 16 GB dataset or regenerate with
   the McGill backgrounds.

## 8. Extension angles (what the authors have and have not done since)
Already done by the group: inducing the ontology with DL-Learner (KR-22), modifying what the
network "perceives" through mapping networks (2023), ImageNet transfer (2023).
Open, per the paper's own future-work list: abductive / belief-revision handling of
inconsistent or absent justifications; using justifications to find dataset bias or missing
ontology axioms. Other obvious gaps: non-synthetic data with a real ontology, non-CNN
backbones (ViT / CLIP features), comparison against TCAV and concept-bottleneck models on the
same concepts, and faithfulness metrics for the justifications rather than "correct vs
dataset labels".

## 10. Run log (2026-12-03)

**Environment.** `python3.11 -m venv .venv`; TensorFlow 2.22 CPU, tf-keras 2.22, Keras 3.15,
numpy, pandas, scikit-learn, pillow, h5py, matplotlib, owlready2. `tensorflow-metal` 1.2.0 is
incompatible with TF 2.22 (dlopen error) and was removed; everything runs on CPU, which is
enough (Stage 1 ≈ 5 min per network, Stage 2 ≈ 6 s per mapping-network run).
Keras 3 cannot read the authors' `.hdf5` files (5-D input shape, list-valued BatchNorm axis);
`tf_keras` reads them correctly (`scripts/xtrains_models.py`, kernel values verified against
the raw h5).

**Sample.** `scripts/01_select_and_fetch_sample.py` drew 50 000 images (seed 42) so that each
of TypeA/B/C has ≥ 17 500 positives and negatives (A 23 100 / 26 900, B 26 269 / 23 731,
C 22 054 / 27 946), then fetched only those files from the remote zip by HTTP range request
(23 min, 1.6 GB, 0 failures). Images in `data/sample50k/images/`, labels in `selected.csv`.

**Stage 1 (`scripts/02_evaluate_main_networks.py`).** Inputs scaled to [0,1] (probe: 99.6 % vs
90.6 % raw for NNA). Accuracy of the authors' models on our sample:

| Network | paper test acc | all 50k | balanced 10k draw | activation features |
|---|---|---|---|---|
| NNA | 0.9935 | 0.9929 | 0.9921 | 2 160 |
| NNB | 0.9860 | 0.9749 | 0.9743 | 2 144 |
| NNC | 0.9875 | 0.9850 | 0.9878 | 2 288 |

Activations = Flatten output (2 048) + every dense-head BatchNorm output, cached as float16
in `results/activations_NN?.npy` with the layer slices in `activation_feature_layout_NN?.json`.
(The paper's models had 10 480 / 10 464 / 10 608 features; see the pooling discrepancy in §4.)

**Stage 2 (`scripts/03_train_mapping_networks.py`).** 3 networks × 11 concepts × 20 repeats =
660 mapping networks, each 800/200/1 000 balanced samples, two architectures (single sigmoid
neuron or 10-5-1 MLP) chosen on validation, Adam 1e-3, BCE, early stopping patience 15. Wall
time ≈ 75 min on CPU (MLP chosen 393 times, single neuron 267).

## 11. Result: Figure 3 reproduced

`results/stage2_fig3.png` (chart), `results/stage2_fig3_summary.csv` (mean ± std per
network × concept), `results/stage2_fig3_mapping_accuracy.csv` (all 660 runs),
`results/stage2_vs_paper_table1.csv` (12 relevant concepts against the paper's Table 1
"Dense Layers" column), `results/mapping_networks/` (the 660 trained models, their splits,
and the feature standardisation).

Mean test accuracy over 20 repeats (relevant concepts in bold):

| concept | NNA | NNB | NNC |
|---|---|---|---|
| a ∃has.FreightWagon | **0.932** | **0.969** | **0.933** |
| b WarTrain | **0.987** | 0.755 | 0.835 |
| c EmptyTrain | **0.995** | 0.969 | 0.985 |
| d ∃has.ReinforcedCar | **0.994** | 0.599 | 0.631 |
| e PassengerTrain | 0.774 | **0.938** | 0.838 |
| f LongTrain | 0.852 | **0.975** | 0.958 |
| g FreightTrain | 0.879 | **0.953** | 0.906 |
| h ∃has.LongWagon | 0.689 | **0.794** | **0.982** |
| i RuralTrain | 0.762 | 0.794 | **0.982** |
| j MixedTrain | 0.798 | 0.857 | **0.954** |
| k ∃has.OpenRoofCar | 0.521 | 0.577 | 0.564 |

Against the paper's Table 1 numbers for the 12 relevant concepts the mean absolute
difference is 0.005 (largest: NNA WarTrain +0.015, NNC ∃has.FreightWagon −0.013). The
qualitative claims of Sec. 4.1 all hold on our run: relevant concepts are the best-extracted
for each network; ∃has.OpenRoofCar is not extractable from any network (0.52–0.58);
∃has.LongWagon is weakly extractable from NNB (0.79) where it is redundant given LongTrain and
PassengerTrain; LongTrain is extractable from NNC (0.96) despite being non-relevant, which the
paper attributes to dataset bias (most TypeC trains are long); and EmptyTrain is extractable
from all three networks, as in the paper's own figure.

Caveats: our activation vectors are 2 144–2 288 wide (five-pooling-stage repo models) versus
the paper's ~10 500, and the authors' exact 20 sample draws are unknown, so agreement is at
the level of means and ordering, not individual runs.

## 12. End-to-end demo: image → classification → concepts → justification

`scripts/04_explain_image.py <image or sample name> [NNA NNB NNC]` runs the whole pipeline
of the paper on one image and writes `results/explanations/<name>.json`:

1. main network output (TypeX yes/no, probability);
2. the four relevant concepts for that network, read off the main network's activations by
   the best-validation mapping network from Stage 2 (`results/mapping_networks/`);
3. an ABox with each detected concept asserted and each undetected one negated, as the
   paper does (¬PassengerTrain(i1) in Fig. 7);
4. a minimal justification of the output from the ontology + ABox, computed by
   `ontology/xtrains_axioms.py`: HermiT entailment checks over the 24 TBox axioms + ABox
   assertions, contracting one unit at a time (Horridge's contraction phase; one
   justification, not all of them). For a negative output the target is ¬TypeX(i), proved
   by inconsistency when TypeX(i) is added. About 30 reasoner calls, ~10 s per network.

Run on sample `0000029` (TypeA = 1, TypeB = 1, TypeC = 0; all 12 concept detections agreed
with the dataset labels):

| Network | output | ABox from mapping networks | justification found |
|---|---|---|---|
| NNA | TypeA yes (p=1.00) | ∃has.FreightWagon, WarTrain, ¬EmptyTrain, ∃has.ReinforcedCar | TypeA ≡ WarTrain ⊔ EmptyTrain; WarTrain(i) |
| NNB | TypeB yes (p=1.00) | ∃has.FreightWagon, ¬PassengerTrain, LongTrain, FreightTrain | TypeB ≡ PassengerTrain ⊔ LongFreightTrain; LongFreightTrain ≡ LongTrain ⊓ FreightTrain; LongTrain(i); FreightTrain(i) |
| NNC | TypeC no (p=0.00) | ∃has.FreightWagon, ¬RuralTrain, ¬MixedTrain, ∃has.LongWagon | TypeC ≡ RuralTrain ⊔ MixedTrain; ¬RuralTrain(i); ¬MixedTrain(i) |

The NNB justification is exactly the paper's Figure 7. Limitations: one justification per
image (the paper's Table 2 counts all of them, which needs the hitting-set phase or the OWL
API explanation library); ~10 s per image, so Table 2's 3 000 images would take ~8 h here.

## 9. Source links
- AAAI page: https://ojs.aaai.org/index.php/AAAI/article/view/16626
- Paper PDF: https://userweb.fct.unl.pt/~jleite/papers/aaai21.pdf
- XTRAINS repo: https://bitbucket.org/xtrains/dataset/
- XTRAINS downloads: https://xtrains.di.fct.unl.pt/
- SlidesLive talk: https://slideslive.com/38948822/
- Leite 2022 seminar slides: https://xaiseminars.doc.ic.ac.uk/materials/2022-06-09_Leite.pdf
- KR-22 paper: https://proceedings.kr.org/2022/45/
- arXiv 2023: https://arxiv.org/abs/2303.02655
- NOVA thesis record (Leite's group): https://run.unl.pt/handle/10362/113651 (host refused connection today)
