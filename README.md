# FloodLens

## The project in plain English

FloodLens compares a computer's flood map with a reference map made from a historical flood dataset. Cyan marks predicted flooding. False alarms and missed flooding are shown separately so readers can inspect failures.

**What is proven:** the published experiments can be reproduced, including an untouched second-event evaluation. **What is not proven:** dependable flood detection in a new region. The simple radar baseline outperformed the CNN on overlap in both published events. This is a research experiment, not an emergency service.

The next experiment uses only the original training events for model selection. France and Sweden remain historical evaluation records, not tuning data. See `development.py` for leave-one-event-out comparisons. A future final test needs a new event and a committed test plan before accessing its labels.

[Open the historical flood replay](https://mykeil-tzul.github.io/floodlens/)

FloodLens lets you inspect what a model sees in Sentinel-1 radar during a flood. Choose a tile from the Albania final test, the Sweden final test, or the France development replay and compare the radar, predicted flood area, reference annotation, and a simple radar threshold. Sort by misses or false alarms to find difficult examples.

## Training and evaluation

I sampled 15 paired radar and mask chips per activation from [MMFlood](https://zenodo.org/records/6534637). The model trains on three activations and evaluates on 15 sampled chips from a separate activation, [EMSR265](https://mapping.emergency.copernicus.eu/activations/EMSR265/). None of that activation’s tiles enter training or threshold selection. The sample is a small experiment and does not estimate performance across all floods.

The model reads Sentinel-1 VV and VH intensity, converts it to a clipped log scale, and predicts flood masks with a small convolutional network. I choose both methods’ cutoffs using training pixels. On the sampled France activation, the CNN reached 21.9% IoU, 31.7% precision, and 41.5% recall. The radar threshold reached 34.8% IoU, 46.7% precision, and 57.6% recall. The first unweighted model predicted no flood pixels at its default cutoff. I inspected that result during development, then used class weighting and selected the final cutoff on training data. The France activation never enters fitting, but since I inspected an early result, these scores are exploratory rather than a blind final benchmark. Both use 128×128 pixels per chip for this demo. Read precision, recall, and IoU alongside each replay because aggregate results can hide failures on individual tiles.

The static site serves precomputed outputs. This is a historical research demo. The maps are unsuitable for routing, emergency response, or decisions about current flooding.

## Reproduce

```sh
python -m pip install -r requirements.txt
python fetch_mmflood.py data
python train.py data
python -m unittest discover -s tests
python -m http.server 8000 --directory site
```

The downloader fetches byte ranges from Zenodo’s archive and checks each extracted file against its ZIP checksum. Radar and label GeoTIFFs are fetched separately and are not bundled in the repo.

## Credits

Radar and reference masks are adapted from [MMFlood by Fabio Montello, Edoardo Arnaudo, and Claudio Rossi](https://zenodo.org/records/6534637), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Preview images were resized, contrast-scaled, and colorized. Event identifiers and source mapping come from Copernicus Emergency Management Service. Background map tiles are by [OpenStreetMap contributors](https://www.openstreetmap.org/copyright).

## Frozen final test · Western Sweden, February 2020

I selected [Copernicus activation EMSR427](https://mapping.emergency.copernicus.eu/activations/EMSR427/) and committed the [sampling rule, checkpoint hash, and cutoffs](final-test-plan.json) before downloading the 30 selected tile pairs. I ran the original model and threshold without refitting or retuning either one. Switch between Sweden and France in the replay to see both experiments.

| Sweden final test | IoU | Precision | Recall | False positives | Missed flood pixels |
| --- | ---: | ---: | ---: | ---: | ---: |
| CNN | 5.17% | 5.62% | 39.11% | 44,957 | 4,171 |
| Radar threshold | 5.85% | 7.48% | 21.17% | 17,943 | 5,400 |

The CNN found more of the labeled flood pixels and produced roughly 2.5 times as many false alarms as the threshold. The threshold had slightly better overlap, and both methods performed poorly on this event. The gap from France is a warning about how these methods transfer across floods. Results are pooled pixel counts from 30 sampled tiles in one new activation.

```sh
python fetch_mmflood.py data/sweden --event EMSR427 --tiles 30
python final_test.py data/sweden
```

[Final test results by tile](site/final-results.json) include the original checkpoint hash and both cutoffs for independent reproduction.

The page header uses a resized [Landsat 8 view of the 2013 Elbe flood](https://commons.wikimedia.org/wiki/File:NASA_Earth_-_Elbe-Hochwasser_7_Juni_2013.jpg), credited to the U.S. Geological Survey and NASA Earth Observatory. The header image is illustrative. The model replay displays MMFlood radar and masks.

## Development experiment: more training is not enough

I compared 12 and 24 training epochs using three development events. For each fold, one whole event is reserved for validation and two are used for fitting and cutoff selection. France and Sweden are excluded. Equal-event mean CNN IoU rose from **2.37% to 3.23%**, but the radar threshold averaged **9.66%**. The longer run helped two events and hurt one. This suggests weak transfer across events; it does not justify replacing the published model.

Run `python develop.py path/to/mmflood --output research/development.json` to reproduce the six folds. The report records input hashes, per-event counts, and cutoffs. It never overwrites `model.pt` or the existing final results. Choosing 24 epochs is a development decision, not a new final score. A future release needs broader development data and a new, preregistered untouched event after the training recipe is fixed. The subsequent spatial-context experiment below freezes and evaluates a new Albania event.

## Spatial-context model and a new frozen test

I tested a random forest using radar intensity plus local 3×3 and 9×9 averages. Across the three development events, equal-event mean IoU was **14.98%**, versus **9.66%** for the radar baseline and **3.23%** for the longer-trained CNN. This motivated testing the forest, not claiming it was ready for use.

I committed the model hash, 0.5 probability cutoff, baseline cutoff and [test plan](context-final-plan.json) before downloading EMSR501, the [February 2021 Albania activation](https://mapping.emergency.copernicus.eu/activations/EMSR501/). The request was for up to 30 paired chips; only six exist in this archive activation, so all six were evaluated once.

| Albania final test | IoU | Precision | Recall |
| --- | ---: | ---: | ---: |
| Spatial-context forest | 15.80% | 17.21% | 65.90% |
| Radar threshold | 17.09% | 21.87% | 43.88% |

The forest found more labeled flood pixels but produced more false alarms and lost on overlap. This does not establish a superior flood detector. The six-tile result is narrow, and all France/Sweden results remain unchanged. The replay lets readers inspect the tradeoff rather than hiding it.

Reproduce development with `python context_experiment.py path/to/mmflood`. For the frozen final model, fetch with `python fetch_mmflood.py data/albania --event EMSR501 --tiles 30`, then run `python context_final.py data/albania`. Load only the bundled, hash-checked model artifact; external joblib files are executable and untrusted. Refit separately with `python context_model.py path/to/mmflood --output research/refitted-context.joblib`; this command refuses to overwrite the frozen checkpoint.
