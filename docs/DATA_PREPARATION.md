# Data Preparation

Datasets are not included. Download them from official sources and convert annotations to COCO format.

BDD100K:
```text
data/bdd100k/
├── images/
│   ├── train/
│   └── val/
└── annotations/
    ├── bdd100k_train.json
    └── bdd100k_val.json
```

MTSD:
```text
data/mtsd/
├── images/
│   ├── train/
│   └── val/
└── annotations/
    ├── mtsd_train.json
    └── mtsd_val.json
```

The number of categories in the COCO annotation must match `num_classes` in the config. MTSD uses 313 categories; replace the placeholder names in the config with official category names when available.
