_base_ = '../fadet_yolox_s_8xb8-300e_mtsd.py'

model = dict(neck=dict(fadet_cfg=dict(fusion_mode='concat')))
