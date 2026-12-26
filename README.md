# ☀️ Solar Panel Defect Classifier

A deep-learning web app that looks at a photo of a solar panel and classifies its condition into one of six categories, so dirty or damaged panels can be flagged for cleaning or inspection.

**[Live demo](https://solar-panel-defect-classifierbyks.streamlit.app/)** · Built with TensorFlow/Keras, EfficientNetB0 and Streamlit

![App screenshot](screenshots/app_result.png)

## What it does

Upload a panel image and the app returns:
- the predicted class and confidence score
- the top-3 predictions with probabilities
- an **"Uncertain"** answer when the model's confidence is below 60%, instead of guessing

**Classes:** Bird-drop · Clean · Dusty · Electrical-damage · Physical-Damage · Snow-Covered

## Results

Evaluated on a held-out validation set of **177 images** (20% split, seed 42).

| Metric | Value |
|---|---|
| Accuracy | **81.4%** |
| Macro F1 | **0.823** |
| Macro recall / precision | 0.840 / 0.826 |

| Class | Precision | Recall | F1 | Images |
|---|---|---|---|---|
| Bird-drop | 0.818 | 0.800 | 0.809 | 45 |
| Clean | 0.717 | 0.971 | 0.825 | 34 |
| Dusty | 0.929 | 0.605 | 0.732 | 43 |
| Electrical-damage | 0.778 | 0.875 | 0.824 | 16 |
| Physical-Damage | 0.714 | 0.789 | 0.750 | 19 |
| Snow-Covered | 1.000 | 1.000 | 1.000 | 20 |

![Confusion matrix](screenshots/confusion_matrix_v2.png)

**Reading the confusion matrix:** Snow-Covered is classified perfectly. The weak spot is **Dusty**, with only 60% recall: 8 Dusty panels were predicted as Clean and 6 as Bird-drop. Light dust is visually subtle and sits close to "Clean" in this dataset. In a real plant this is the costly mistake, since a panel that needs cleaning goes unflagged.

### Confidence threshold

Predictions below a confidence threshold are returned as "Uncertain". Chosen from the validation set:

| Threshold | Images answered | Accuracy on answered |
|---|---|---|
| 0.5 | 89% | 84.8% |
| **0.6 (used)** | **77%** | **87.5%** |
| 0.7 | 66% | 90.6% |
| 0.8 | 54% | 93.8% |

The threshold was picked on the same 177 images used for validation, so these figures are indicative, not a final guarantee.

## Approach

- **Data:** 886 labelled solar panel images in 6 classes (provided through my course). 709 images for training, 177 for validation. Classes are imbalanced (Physical-Damage is the smallest), so class weights were used in training.
- **Model:** EfficientNetB0 pretrained on ImageNet with a **frozen backbone** (transfer learning), plus random flip / rotation / zoom augmentation, global average pooling, dropout (0.2), a 512-unit dense layer and a 6-way softmax.
- **Tuning:** Keras Tuner random search (5 trials) over augmentation strength, dropout, dense units and learning rate. Final training used early stopping on validation accuracy.
- **Models compared:** custom CNNs trained from scratch, MobileNetV2 and EfficientNetB0 (transfer learning); see the table below.

## Models tried

| Model | Best epoch | Last epoch | Notes |
|---|---|---|---|
| Custom CNN (3 conv layers, 20 epochs) | 64% | 63% | Train accuracy ~99.9%: heavy overfitting |
| Custom CNN + BatchNorm + Dropout | 30% | 25% | Validation unstable (7-30%) |
| Deeper CNN + augmentation (extra conv blocks, BatchNorm) | 24% | 24% | Collapsed to a single class on validation |
| MobileNetV2 (frozen backbone) | 77% | 73% | |
| EfficientNetB0 (frozen backbone) | 84% | 80% | |
| EfficientNetB0 + augmentation + Keras Tuner | n/a | **81.4%** | Retrained and verified on the reloaded `.keras` model |

Validation accuracy on 177 images, so single-epoch numbers can swing by several points. Transfer learning clearly beat training from scratch on this small dataset; differences among the transfer-learning runs are within noise.

## A bug I found along the way

My first saved model (`.h5` format) scored about 84% during training, but the deployed app was clearly weaker. Evaluating the saved file showed only **75.1%** accuracy. I rebuilt the model and tested save/reload agreement on all 177 validation images:

| Format | Prediction agreement after save → reload |
|---|---|
| HDF5 (`.h5`) | 85.9%. About 14% of predictions changed |
| Native Keras (`.keras`) | **100%** |

The legacy `.h5` round trip was silently altering the model, so the app now uses the `.keras` format, and the numbers above are measured on the reloaded `.keras` file, i.e. what is actually deployed.

## Limitations

- **Small dataset** (886 images). With 177 validation images, expect roughly ±6 points of uncertainty on any accuracy figure.
- **No separate test set.** The validation set was also used for early stopping and for choosing the confidence threshold, so reported numbers are somewhat optimistic.
- **Image source.** The images are close-up web-style photos, not drone or thermal imagery from a real plant, so performance on real field images is unknown.
- **One label per image.** A panel that is both dusty and cracked can only receive one label.
- **Out-of-distribution input.** The confidence threshold reduces, but does not eliminate, confident answers on non-panel images.
- This is a **screening aid, not a replacement for professional inspection.**

## Run it locally

```bash
git clone https://github.com/Khyatisinha25/solar-panel-defect-classifier.git
cd solar-panel-defect-classifier
pip install -r requirements.txt
streamlit run app.py
```

Requires TensorFlow 2.16+ (the model uses the Keras 3 `.keras` format).

## Project structure

```
├── app.py                      # Streamlit app
├── effnetb0_transfer.keras     # trained model
├── class_names.json            # class label order
├── notebooks/
│   ├── Solar_Panel_Classification.ipynb   # data exploration, baselines, tuning
│   └── Solar_Panel_Retrain.ipynb          # retraining, .keras save/reload check, evaluation
├── screenshots/
├── requirements.txt
└── README.md
```

## Possible next steps

- Grad-CAM heatmaps to show which part of the image drives each prediction
- A proper train/validation/test split and a near-duplicate image check
- Unfreezing the top EfficientNet layers for true fine-tuning
- Testing on real plant imagery

## Author

**Khyati Sinha** · [GitHub](https://github.com/Khyatisinha25) · [LinkedIn](https://linkedin.com/in/khyati-sinha2510)