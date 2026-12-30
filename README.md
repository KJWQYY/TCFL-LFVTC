# TCFL-LFVTC
## Environment

```bash
pip install -r requirements.txt
```
## Datasets
We performed our experiments on two datasets, MovieNet and MM-Douban. 
### MovieNet
MovieNet: The original MovieNet dataset is available at https://movienet.github.io/.
### MM-Douban

#### Dataset Splits

We provide the official dataset splits used in our experiments on MM-Douban: https://pan.baidu.com/s/1G32-pMcHa72kt-n2N8a7qA  Code:krwm

Each split file contains only the IMDb IDs of the movies assigned to the corresponding training, validation, or test set.

Please organize the split files as follows:

```text
TCFL-LFVTC/
├── data/
│   └── Douban2595/
│       └── split/
│           ├── train.json
│           ├── val.json
│           └── test.json
├── ...
└── README.md
```
#### Label
We provide the labels for MM-Douban:https://pan.baidu.com/s/1Xh_ndijhlDGJjbT3vmRFJg Code:8xbv
#### Metadata

We provide movie metadata for MM-Douban, including cast and crew IDs, ratings, synopses, and box office information.

- https://pan.baidu.com/s/1KpfIBpAxsIXiF70sairntw Code: utxg

#### Reviews

We provide filtered movie reviews for MM-Douban, indexed by IMDb ID. The reviews have been processed to reduce potentially identifying information.

- https://pan.baidu.com/s/1PwHjZZvkxqRYBkWktt__LQ Code: qxiz
## Feature Preparation
### Pre-extracted Features

We provide the pre-extracted features for reproducibility.

- MM-Douban: https://pan.baidu.com/s/1jUsNOoeTSCk5AvYoq7WVIw Code: csti
- MovieNet: https://pan.baidu.com/s/17rZdMVMUNlxYDTc7K0s5oQ Code: ax6b
  Please organize the extracted files as follows:

```text
TCFL-LFVTC/
├── data/
│   ├── MovieNet/
│   │   ├── features/
│   │   ├── label/
│   │   ├── meta/
│   │   └── split/
│   └── Douban2595/
│       ├── features/
│       ├── label/
│       ├── label_T/
│       ├── meta/
│       └── split/
└── ...
```

### Feature Extraction
If you prefer to extract the features yourself, please follow the steps below.
We take MovieNet as an example.
**Step 1. Data preprocessing**

```bash
bash data/MovieNet/prepare_data.sh
```

**Step 2. Feature extraction**

```bash
bash data/MovieNet/features/prepare_features.sh
```
## Model
https://pan.baidu.com/s/1uFXaxMzmhbf3srb5MG3R1A Code:hqa8
## Train and Evaluate
```bash
  bash run.sh
```
