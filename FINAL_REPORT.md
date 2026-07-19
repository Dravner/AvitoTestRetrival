# Final result

- Final OOF MAP@10: **0.763882**
- Random OOF MAP@10: 0.763439
- Grouped OOF MAP@10: 0.733704
- OOF Recall@10: 0.967000
- Submission rows: 500
- Predictions per query: 10
- Validation: passed
- SHA-256:
  `7e923dc6b5b01f4fa5e1ceece6d9c9e9ae805ae20f9d5f665bfc8d0c12f76a6d`

Final blend:

```text
0.90 × random-fold mean-softmax rank
+ 0.10 × grouped-fold median rank
```

Reproduce:

```bash
python3 scripts/run_full_pipeline.py \
  --config configs/pipeline_max_quality.yaml
```
