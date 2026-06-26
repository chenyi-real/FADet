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

_base_ = './fadet_yolox_s_8xb8-300e_bdd100k.py'

data_root = 'data/mtsd/'
# TODO: Replace placeholder class names with official MTSD categories from the
# COCO annotation categories or the official category file.
mtsd_classes = tuple(f'mtsd_{i:03d}' for i in range(313))
metainfo = dict(classes=mtsd_classes)

model = dict(bbox_head=dict(num_classes=313))

train_dataloader = dict(dataset=dict(dataset=dict(
    data_root=data_root,
    ann_file='annotations/mtsd_train.json',
    data_prefix=dict(img='images/train/'),
    metainfo=metainfo)))
val_dataloader = dict(dataset=dict(
    data_root=data_root,
    ann_file='annotations/mtsd_val.json',
    data_prefix=dict(img='images/val/'),
    metainfo=metainfo))
test_dataloader = val_dataloader
val_evaluator = dict(ann_file=data_root + 'annotations/mtsd_val.json')
test_evaluator = val_evaluator
