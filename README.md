# Smart Product Pricing: Amazon ML Challenge 2025

A multimodal machine learning system that predicts the price of a product from its **text description** and its **image**. It was built for the Amazon ML Challenge 2025, a national competition with 70,000+ participants.

<!-- DRAFT NOTE: This README is written from the project description. Before publishing, push the real code and check every file name, command and result against it, then delete this note. -->

---

## Table of contents

1. [The problem](#the-problem)
2. [Results](#results)
3. [Approach](#approach)
4. [Feature engineering](#feature-engineering)
5. [Modeling](#modeling)
6. [Evaluation metric](#evaluation-metric)
7. [Tech stack](#tech-stack)
8. [Repository structure](#repository-structure)
9. [Setup and usage](#setup-and-usage)
10. [Limitations](#limitations)
11. [Future work](#future-work)
12. [Author](#author)

---

## The problem

Online sellers must set a price for every product. A price that is too high loses customers and one that is too low loses money. Given a product's description and photo, the goal is to predict a fair price automatically. The challenge dataset covers about 75,000 products, which makes manual rules impractical.

## Results

| Item | Value |
|------|-------|
| Products used | 75K |
| Engineered features | 50+ |
| Metric | SMAPE (lower is better) |
| Best score | 48.73 |
| Competition rank | Under 1,500 of 70,000+ participants |

## Approach

The system uses two sources of information because each one explains part of the price:

- **Text** tells us about brand, quantity, size, material and category (for example "pack of 12" or "stainless steel").
- **Images** show quality, design and product type that the text may miss.

```
 Product text  --> Sentence Transformer embeddings ---+
                                                      |
 Product image --> Computer vision features ----------+--> combined feature table --> XGBoost --> predicted price
                                                      |
 Extracted fields (quantity, units, etc.) ------------+
```

## Feature engineering

- **Text embeddings:** descriptions are converted into numeric vectors with Sentence Transformers so that similar products get similar vectors.
- **Image features:** visual features are extracted with a pretrained computer vision model.
- **Preprocessing:** text cleaning and consistent formatting.
- **Missing values:** filled with sensible defaults or indicator flags.
- **Outlier treatment:** extreme prices and values are handled so they do not dominate training.
- **Result:** 50+ predictive features per product.

## Modeling

An ensemble of **XGBoost** models is trained on the combined feature table. Gradient boosting is a strong choice for mixed tabular features, trains quickly, and handles non-linear relationships between features and price. Hyperparameters were tuned to reduce SMAPE and improve generalization.

## Evaluation metric

The competition used **SMAPE** (Symmetric Mean Absolute Percentage Error):

```
SMAPE = mean( |predicted - actual| / ((|actual| + |predicted|) / 2) ) x 100
```

It measures the average percentage error and treats over- and under-prediction symmetrically. Lower is better.

## Tech stack

Python, Pandas, NumPy, Sentence Transformers, PyTorch, scikit-learn, XGBoost

## Repository structure

<!-- Update after you push the real files. -->

```
.
├── data/             # dataset (not included)
├── notebooks/        # exploration, features, training
├── src/              # feature extraction and model code
├── requirements.txt
└── README.md
```

## Setup and usage

```bash
git clone https://github.com/Pawann30/Smart-Product-Pricing.git
cd Smart-Product-Pricing
pip install -r requirements.txt
```

<!-- Replace with your real commands. -->

```bash
python src/extract_features.py   # build text and image features
python src/train.py              # train the XGBoost model
python src/predict.py            # generate predictions
```

The competition dataset is not included. Place it in `data/` as described in the competition instructions.

## Limitations

- Prices depend on brand and market context that may not appear in the description.
- Image features add compute cost.
- A SMAPE of 48.73 shows there is still large room for improvement.

## Future work

- Fine-tune a multimodal model that reads text and images together.
- Extract structured fields (brand, quantity, unit) more carefully.
- Add cross-validation and model stacking.

## Author

Pawan Raj Prajapati: [GitHub](https://github.com/Pawann30) | [LinkedIn](https://www.linkedin.com/in/pawan-raj-prajapati30/)
