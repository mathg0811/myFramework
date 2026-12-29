# COCO Check
Checks the inference and evaluation path of the framework against numbers that others published: official YOLOX files on
COCO val2017. Configuration only; there is no code here.

## Result
| Model | Images | AP, measured | AP, published | AP50 |
|-------|--------|--------------|---------------|------|
| YOLOX-nano, 416 px | all 5,000 | 25.9 % | 25.8 % | 41.5 % |
| YOLOX-s, 640 px | first 500 | 44.2 % | not comparable | 62.8 % |

- YOLOX-nano on all 5,000 images reproduces the published value, so image scaling, colour order, box decoding,
  non-maximum suppression, and the metric agree with the reference.
- The YOLOX-s number covers only the first 500 images. It shows that a second model runs, and must **not** be compared with
  the published 40.5 %.
- Published values: [YOLOX README](https://github.com/Megvii-BaseDetection/YOLOX#benchmark), release 0.1.1rc0.
- Full reports with code version, libraries, and processor: [`reports/`](reports/).

## Repeat it
The images are tier B ([`DATA_POLICY.md`](../../docs/DATA_POLICY.md) §1): they stay on the machine, and only metrics are published.

```bash
mkdir -p runs/coco/raw && cd runs/coco/raw
curl -O https://s3.amazonaws.com/images.cocodataset.org/zips/val2017.zip
curl -O https://s3.amazonaws.com/images.cocodataset.org/annotations/annotations_trainval2017.zip
unzip -q val2017.zip && unzip -q annotations_trainval2017.zip && cd ../../..
uv run visionarch-next ingest projects/coco_check/configs/ingest_all.yaml
uv run visionarch-next evaluate projects/coco_check/configs/evaluate_nano.yaml
```

The model file is fetched on first use and verified by its SHA-256.
