# Model weights

The trained weights are not stored in GitHub because each file is about 50 MB.
They are saved as a Kaggle dataset and attached to the notebook as input.

| File | Model | Validation score |
|---|---|---|
| my_unet.pth | My U-Net (from scratch) | 0.5814 |
| unet_effnetb3_x2.pth | U-Net + EfficientNet-B3 (pretrained), 2x input | 0.7105 |
| fpn_effnetb3_x2.pth | FPN + EfficientNet-B3 (pretrained), 2x input | 0.7205 |
| Unet_tu-efficientnet_b3_x2_f0.pth | DefectNet fold 0 | 0.7337 |
| Unet_tu-efficientnet_b3_x2_f1.pth | DefectNet fold 1 | 0.7367 |
| Unet_tu-efficientnet_b3_x2_f2.pth | DefectNet fold 2 | 0.7359 |
