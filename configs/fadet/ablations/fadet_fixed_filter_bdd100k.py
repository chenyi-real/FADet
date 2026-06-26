_base_ = '../fadet_yolox_s_8xb8-300e_bdd100k.py'

model = dict(neck=dict(fadet_cfg=dict(learnable_filter=False)))
