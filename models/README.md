# Model weights

The project uses the **pretrained** `yolo11s.pt` model from Ultralytics (trained on the public COCO dataset).
It was **not** trained on any custom data for this project.

* On first use the file is downloaded automatically into `models/weights/` and reused afterwards.
* The weights are not bundled in the ZIP (about 19 MB).
* Offline install: download `yolo11s.pt` from <https://github.com/ultralytics/assets/releases> and copy it into `models/weights/`.
* To use a different size (e.g. `yolo11n.pt` for speed, `yolo11m.pt` for accuracy) change `MODEL_NAME` and `MODEL_URL` in `config/settings.py`.
