# TCFL-LFVTC
## Environment

```bash
pip install -r requirements.txt
```
## Datasets
We performed our experiments on two datasets, MovieNet and MM-Douban. 
### MovieNet
MovieNet: https://movienet.github.io
### MM-Douban
### Features
MM-Douban: https://pan.baidu.com/s/1rFMebQoZgsFSqEd9lwToqg Code:zydh
### Dataset Splits

We provide the dataset splits for Douban2595: https://pan.baidu.com/s/1G32-pMcHa72kt-n2N8a7qA  Code:krwm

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
### Label
We provide the labels for Douban2595:https://pan.baidu.com/s/1rELUyMWGYjKeriGeWQyAWA Code:qsmx

## Data processing
MovieNet as an example:
### MovieNet
```bash
/data/MovieNet/prepare_data.sh
```
```bash
/data/MovieNet/features/prepare_features.sh
```
## Model
https://pan.baidu.com/s/1uFXaxMzmhbf3srb5MG3R1A Code:hqa8
## Train and Evaluate
```bash
  python stage_one.py && python stage_two.py
```
