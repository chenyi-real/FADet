custom_imports = dict(
    imports=[
        'projects.FADet.fadet.models.layers.dct_utils',
        'projects.FADet.fadet.models.layers.frequency_decomposition',
        'projects.FADet.fadet.models.layers.attention',
        'projects.FADet.fadet.models.layers.dfim',
        'projects.FADet.fadet.models.layers.cffm',
        'projects.FADet.fadet.models.layers.fadet_block',
        'projects.FADet.fadet.models.necks.fadet_fpn',
        'projects.FADet.fadet.models.necks.fadet_yolox_pafpn',
    ],
    allow_failed_imports=False)

_base_ = '../retinanet/retinanet_r50_fpn_1x_coco.py'

data_root = 'data/bdd100k/'
bdd100k_classes = (
    'pedestrian', 'rider', 'car', 'truck', 'bus', 'train', 'motorcycle',
    'bicycle', 'traffic light', 'traffic sign')
metainfo = dict(classes=bdd100k_classes)

fadet_cfg = dict(
    patch_size=8,
    low_ratio=1 / 8,
    mask_mode='zigzag',
    learnable_filter=True,
    input_mode='feature',
    num_heads=4,
    ffn_ratio=4,
    sr_ratio=2,
    dilation=2,
    fusion_mode='full',
    residual=True)

model = dict(
    neck=dict(
        _delete_=True,
        type='FADetFPN',
        in_channels=[256, 512, 1024, 2048],
        out_channels=256,
        start_level=1,
        add_extra_convs='on_input',
        num_outs=5,
        fadet_cfg=fadet_cfg,
        fadet_start_level=0,
        fadet_end_level=-1,
        enable_fadet=True),
    bbox_head=dict(num_classes=10))

train_dataloader = dict(dataset=dict(
    data_root=data_root,
    ann_file='annotations/bdd100k_train.json',
    data_prefix=dict(img='images/train/'),
    metainfo=metainfo))
val_dataloader = dict(dataset=dict(
    data_root=data_root,
    ann_file='annotations/bdd100k_val.json',
    data_prefix=dict(img='images/val/'),
    metainfo=metainfo))
test_dataloader = val_dataloader
val_evaluator = dict(ann_file=data_root + 'annotations/bdd100k_val.json')
test_evaluator = val_evaluator
