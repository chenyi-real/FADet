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

_base_ = '../yolox/yolox_s_8xb8-300e_coco.py'

img_scale = (640, 640)
data_root = 'data/bdd100k/'
dataset_type = 'CocoDataset'
backend_args = None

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
        type='FADetYOLOXPAFPN',
        base_neck_cfg=dict(
            type='YOLOXPAFPN',
            in_channels=[128, 256, 512],
            out_channels=128,
            num_csp_blocks=1,
            use_depthwise=False,
            upsample_cfg=dict(scale_factor=2, mode='nearest'),
            norm_cfg=dict(type='BN', momentum=0.03, eps=0.001),
            act_cfg=dict(type='Swish')),
        enhance_channels=[128, 128, 128],
        fadet_cfg=fadet_cfg,
        enable_fadet=True),
    bbox_head=dict(num_classes=10))

train_pipeline = [
    dict(type='Mosaic', img_scale=img_scale, pad_val=114.0),
    dict(type='RandomAffine', scaling_ratio_range=(0.1, 2), border=(-320, -320)),
    dict(type='MixUp', img_scale=img_scale, ratio_range=(0.8, 1.6), pad_val=114.0),
    dict(type='YOLOXHSVRandomAug'),
    dict(type='RandomFlip', prob=0.5),
    dict(type='Resize', scale=img_scale, keep_ratio=True),
    dict(type='Pad', pad_to_square=True, pad_val=dict(img=(114.0, 114.0, 114.0))),
    dict(type='FilterAnnotations', min_gt_bbox_wh=(1, 1), keep_empty=False),
    dict(type='PackDetInputs')]

test_pipeline = [
    dict(type='LoadImageFromFile', backend_args=backend_args),
    dict(type='Resize', scale=img_scale, keep_ratio=True),
    dict(type='Pad', pad_to_square=True, pad_val=dict(img=(114.0, 114.0, 114.0))),
    dict(type='LoadAnnotations', with_bbox=True),
    dict(type='PackDetInputs', meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape', 'scale_factor'))]

train_dataset = dict(
    type='MultiImageMixDataset',
    dataset=dict(
        type=dataset_type,
        data_root=data_root,
        ann_file='annotations/bdd100k_train.json',
        data_prefix=dict(img='images/train/'),
        metainfo=metainfo,
        pipeline=[
            dict(type='LoadImageFromFile', backend_args=backend_args),
            dict(type='LoadAnnotations', with_bbox=True)],
        filter_cfg=dict(filter_empty_gt=False, min_size=32),
        backend_args=backend_args),
    pipeline=train_pipeline)

train_dataloader = dict(batch_size=8, num_workers=4, dataset=train_dataset)
val_dataloader = dict(
    batch_size=8,
    num_workers=4,
    dataset=dict(
        type=dataset_type,
        data_root=data_root,
        ann_file='annotations/bdd100k_val.json',
        data_prefix=dict(img='images/val/'),
        metainfo=metainfo,
        test_mode=True,
        pipeline=test_pipeline,
        backend_args=backend_args))
test_dataloader = val_dataloader

val_evaluator = dict(type='CocoMetric', ann_file=data_root + 'annotations/bdd100k_val.json', metric='bbox', backend_args=backend_args)
test_evaluator = val_evaluator

max_epochs = 300
num_last_epochs = 15
train_cfg = dict(max_epochs=max_epochs, val_interval=10)
base_lr = 0.01
optim_wrapper = dict(
    type='OptimWrapper',
    optimizer=dict(type='SGD', lr=base_lr, momentum=0.937, weight_decay=5e-4, nesterov=True),
    paramwise_cfg=dict(norm_decay_mult=0., bias_decay_mult=0.))
auto_scale_lr = dict(base_batch_size=64)  # 8 GPUs x 8 images, or 4 GPUs x 16 images.
