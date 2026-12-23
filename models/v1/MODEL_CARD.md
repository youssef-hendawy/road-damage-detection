# Road damage detector v1

Registered 2026-12-14. Decision support only: a qualified inspector decides on repairs.

- Model: YOLOv8n fine-tuned from COCO-pretrained weights
- Classes: longitudinal_crack, transverse_crack, alligator_crack, pothole
- Training: {'epochs': 30, 'image_size': 640, 'batch': 16, 'seed': 42, 'hardware': 'RTX 4060 Laptop GPU', 'optimizer': 'auto (MuSGD)'}
- Data: {'source': 'RDD2022 (Kaggle copy), augmented and drone images removed', 'train_images': 20077, 'val_images': 4352, 'test_images': 4371, 'split': 'groups of 100 consecutive file numbers per country (approximation)'}
- Test metrics (held-out test set): precision 0.546, recall 0.473, mAP50 0.476, mAP50-95 0.233
- Weakest class: pothole (mAP50 0.363)
- Thresholds: show detections above 0.25, flag for review below 0.4
- Known limits: not measured on Egyptian roads; split is approximate; one training run.

To serve this version: set MODEL_PATH to models/v1/best.pt (or best.onnx).
To roll back: set MODEL_PATH to the previous version folder and restart the service.
