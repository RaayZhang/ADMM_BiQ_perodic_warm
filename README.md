# ABQ periodic warm-start runner

Keep all three code files in the same directory. Run the Python script from that directory. It reads both notebooks as JSON and executes selected cells, so no Jupyter installation or manual notebook execution is needed.

- `ABQ_gptq_aligned_run_periodic_warm.py` is the original runner with a simplified filename. It includes the calibration sampler, the GPTQ baseline and the periodic projection.
- `ABQ10_24.ipynb` provides the solvers and configuration. The runner loads cells abq1024-1, abq1024-2 and the configuration portion of abq1024-4.
- `ABQ.ipynb` supplies the 19 engine cells requested by the bootstrap. This copy contains only those cells. Keep their IDs unchanged. Both notebooks have been cleared of saved outputs.

## Environment and quick check

Use an isolated Python environment with PyTorch installed for your machine. The research environment used PyTorch 2.7.1 and Transformers 5.7.0. Use your cluster's matching PyTorch build. Some tokenizers may require additional packages such as sentencepiece.

```bash
python -m pip install -r requirements.txt
python ABQ_gptq_aligned_run_periodic_warm.py --gram-selftest \
  --zp-sweep shared --zp-exact-warm 8 --zp-exact-every 4 --zp-cheap-warm
```

The self-test needs no pretrained weights or datasets. Look for "Gram self-test passed".

## Local inputs

The script does not download models. Use absolute paths to a complete local Hugging Face model directory with weights, config, tokenizer and any weight index and shards. The model label is for reporting. The path selects the actual checkpoint.

For C4 calibration and WikiText-2 plus C4 evaluation, prepare these files.

| Directory argument | Required file | Purpose |
|---|---|---|
| `--c4-dir` | `en/c4-train.00000-of-01024.json.gz` | C4 calibration |
| `--c4-dir` | `en/c4-validation.00000-of-00008.json.gz` | C4 evaluation |
| `--wt2-dir` | `test-00000-of-00001.parquet` | WikiText-2 raw test split |

C4 files can also sit directly in the specified directory. Each C4 JSON line and each WikiText-2 raw Parquet record needs a text field. For WikiText-2 calibration add `train-00000-of-00001.parquet`. For `--eval wikitext2_val` add `validation-00000-of-00001.parquet`. A WikiText-2-only run can omit the C4 directory with `--cal-dataset wikitext2 --eval wikitext2`. The command-line interface always requires `--wt2-dir` for model runs.

## Example run

The settings below illustrate W3 G128 and periodic warm starts. For a reproduction, match the exact settings of the reference experiment, including the sweep backend, tokenizer, precision, iteration count and projection schedule. Use a fresh output filename for each run.

```bash
python ABQ_gptq_aligned_run_periodic_warm.py \
  --model Qwen3-4B --model-path /path/to/Qwen3-4B \
  --wt2-dir /path/to/wikitext2 --c4-dir /path/to/c4 \
  --cal-dataset c4 --eval wikitext2,c4 --eval-seqlen 2048 \
  --nsamples 32 --seqlen 1024 --seed 0 --dtype bfloat16 \
  --methods zp --bits 3 --group-size 128 --max-iter 80 \
  --zp-sweep shared --zp-exact-warm 8 --zp-exact-every 4 --zp-cheap-warm \
  --out qwen3_4b_w3_g128_periodic_warm.json
```

Use `--data-only` with the model command to check token digests before quantization. For a short integration test, add `--max-layers 1 --no-fp16` and use a different output filename. The runner loads two copies of the model. Add `--offload-fp` if needed to keep the reference copy in host RAM.

The default `--zp-exact-every 1` requests a full search every round. To exercise periodic warm starts, choose an interval greater than 1 and pass `--zp-cheap-warm` with enough iterations to reach cheap rounds. Check the final Step 2 counts and compare the calibration and evaluation digests across runs.

## Verification

This bundle passed the Gram self-test and a CPU end-to-end check using a randomly initialized one-layer Qwen3 model, a local test tokenizer and synthetic C4-format and WikiText-format records. The check exercised both projection paths, PPL evaluation and JSON output. Pretrained weights and datasets are not included.
