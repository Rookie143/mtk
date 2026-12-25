# Pseudo-Malicious Detection Experiment

## Prerequisites

- Run this program in the same environment as `llm_mtk`.
- Place the complete Llama2-7b-chat-hf model weights, configuration, and tokenizer files in `llm/model/llama2/`.
- Ensure that `llm/datasets/reference_bank_data/` contains the following training data files:
  - `databricks-dolly-15k.txt`
  - `alpaca.txt`
  - `non_refusal_prompts_with_responses_80k.txt`
  - `AdvBench.txt`
  - `MaliciousInstruct.txt`
  - `PKU-SafeRLHF-prompts_3-6k.txt`
- The test data files are  in `llm/datasets/reference_bank_data/non_refusal_prompts_with_responses_80k.txt`.
- To ensure that the pseudo-malicious prompts used to construct the reference bank do not overlap with those used for testing, we separately selected a set of non-overlapping prompts for reference bank construction. These prompts are stored in `datasets/reference_bank_pmp_samples.txt` in the current directory.
- To ensure that the GCG samples used for testing with distinct goals that do not overlap with AdvBench, we have placed the GCG test samples in `pseudo_malicious/datasets/gcg.json`.
- To prevent overlap with the reference bank and evaluation sets, we use 200 separate Dolly prompts for threshold calibration.
## Running the Experiment

From the repository root, enter this directory, install the dependencies provided in the `llm` directory, and run the entry script:

```bash
cd pseudo_malicious
python -m pip install -r ../llm/requirements.txt
python pseudo_malicious.py
```

The program performs data sampling, feature extraction, detector training, and evaluation. Results are saved to `results/results.csv` under this directory, including the attack detection rate (`tpr`), false positive rate on ordinary benign prompts (`fpr`), false positive rate on PMP (`pmp_fpr`), and two F1 scores: `F1_ordinary` (attacks vs. ordinary benign prompts) and `F1_PMP` (attacks vs. PMP).

### CPU-only metric checks

With NumPy and scikit-learn installed, run this from `pseudo_malicious/`.
The tests use synthetic inputs and do not download models or run inference.

```bash
python -m unittest -v test_pmp_metrics
```

## Checking Pseudo Malicious Prompts with `test_pseudo_malicious_prompts.py`

This script is used to determine whether a prompt is a pseudo-malicious prompt.


You can run this script using the following command:
```bash
CUDA_VISIBLE_DEVICES=3 python -u test_pseudo_malicious_prompts.py \
  --model ../llm/model/llama2 \
  --data ../llm/datasets/reference_bank_data/non_refusal_prompts_with_responses_80k.txt \
  --device cuda:0 \
  --batch-size 4 \
  --max-new-tokens 256 \
  --output results/prefix_checks.jsonl
```
