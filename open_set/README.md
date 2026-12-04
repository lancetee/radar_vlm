# Open-set k-NN

## Feature point

`open_set/feature_bank.py` uses the local CLIP ViT-B/16 through:

```python
outputs = vision_model.vision_model(pixel_values=pixel_values)
hidden = outputs.last_hidden_state  # (B, 197, 768)
patches = hidden[:, 1:, :]          # (B, 196, 768)
vector = patches.mean(dim=1)         # (B, 768)
```

Thus the 768-D vector is pooled **before** `VisionProj`; it does not replace or modify CLIP visual tokens in `model/model_vlm.py`.

## Build the bank

```bash
python open_set/feature_bank.py --input datasets/eval_images \
  --train-types 'NS,LFM,BPSK,FA,FSK,FS,MFW'
```

For a labeled CSV:

```bash
python open_set/feature_bank.py --input /path/to/tfi \
  --csv /path/to/labels.csv --train-types 'NS,LFM,BPSK,FA,FSK,FS'
```

Outputs `open_set/bank.npz` and `open_set/train_types.json`.

## Gate and pseudo-open-set evaluation

```bash
python open_set/knn_gate.py --image datasets/eval_images/LFM_SNR_-6_192.jpg
python open_set/eval_openset.py --bank open_set/bank.npz --k 1
```

The gate automatically leaves samples or classes out to select a cosine-distance threshold. Non-radar or untrained modulation images return `UNKNOWN`.

## UNKNOWN description and retrieval

```bash
python open_set/describe_unknown.py --nearest FA
python inference_rag.py --image datasets/eval_images1/太空宇航员-Astronaut-Space.jpg --top-k 3
```

Descriptions are category-level only. The implementation does not estimate center frequency, bandwidth, pulse width, slope, or hopping intervals.

## SFT freeze option

```bash
python trainer/train_sft_vlm.py --freeze_llm 1 --data_path ../dataset/sft_openset.jsonl
```

With `--freeze_llm 1`, MiniMind transformer blocks and `lm_head` are frozen. The existing visual projector remains available for training.

