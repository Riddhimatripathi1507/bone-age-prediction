# Bone age prediction from paediatric hand X-rays

An independent project that trains a ResNet-50, with sex as a second input, to predict bone age in months.

**Live website and demo: https://riddhimatripathi1507.github.io/bone-age-prediction/**

**For research and learning only. This is not a medical device, and its output is not a clinical assessment.**

## Result

On 1,425 X-rays that were never used for training, the average error is **6.38 months** (95% range 6.08 to 6.68). Guessing the average age for the child's sex gives 32.72 months. Without the sex input, the same network scores 8.11 months.

One child's estimate can still be off by more than a year, and errors are least certain for the youngest and oldest children.

## How it works

1. Each X-ray is padded to a square in its own background shade, then resized to 512 x 512, so the hand is never stretched.
2. A ResNet-50 pretrained on ImageNet turns the image into 2,048 features. A small layer turns the child's sex into 32.
3. Two final layers read both and give one number, the bone age in months.

## Reproduce it

Import the notebooks into Kaggle in number order and choose **Save Version**, then **Save & Run All**. The first cell of each lists its inputs and settings.

| Notebook | What it does | GPU |
|---|---|---|
| 01 | Downloads and checks the data | No, apart from a one-minute check |
| 02 | Explores ages, sexes and image quality | No |
| 03 | Pads, resizes and splits the X-rays | No |
| 04 | Checks the network and the baselines | T4 x2 |
| 05 | Pilot that chooses the image version | T4 x2 |
| 06 | Trains the final model and the X-ray-only version (1.4 hours) | T4 x2 |
| 07 | Scores both on the test set | T4 x2 |
| 08 | Checks the one-image tool | No |
| 09 | Tests whether the letter markers on the films change the answers | T4 x2 |
| 10 | Tests the demo page with the trained model | No |

## Try it on one X-ray

Use Python 3.11 to 3.13. Download `bone-age-prediction/runs/with_sex/best.pt` from the output of notebook 06 into this folder, then run these here:

```
pip install -r requirements.txt
PYTHONPATH=src python -m boneage.predict --model best.pt --image hand.png --sex girl
python app.py --model best.pt
```

The last command opens a demo page on your own computer. Look at the picture first: the tool gives a number even if there is no hand in it. Choosing the wrong sex shifts the estimate by about 23 months.

## Website

`site/` is a plain website: the results, the method, and a demo that runs the model inside the visitor's browser, so no X-ray is uploaded. Make its model files from `best.pt`, then open it on your computer:

```
pip install onnx==1.24.0
PYTHONPATH=src python tools/export_web_model.py --model best.pt --out site/model
python -m http.server 8000 --directory site
```

Then go to http://localhost:8000. The model files are not on this branch; the live copy, with the trained weights in browser form, is on the `gh-pages` branch. The browser engine in `site/vendor` is ONNX Runtime Web 1.31.1 (MIT licence).

## Tests

```
pip install pytest
PYTHONPATH=src python -m pytest tests
```

## Limits

Covering the letter markers on the films raises the average error by only 0.11 months, but a few single estimates move by more than 6 months.

The X-rays come from two US hospitals, so other places are untested. Each full model was trained once. The data has no actual ages, so the project cannot identify early or late growth.

See [PROGRESS.md](PROGRESS.md) for every result and [data/README.md](data/README.md) for the data. The repository holds no X-rays. Trained weights are only on the `gh-pages` branch, for the website.
