# Composing math and code LoRA adapters on Qwen2.5

How well can two specialist LoRA adapters combine math and coding skills on the same problem? I compared four merging methods on Qwen2.5-1.5B-Instruct: equal weighting, CAT, KnOTS–TIES, and Twin-style routing. I evaluated each merge under FP16 and 4-bit NF4 inference alongside the base model, the two specialists, and a jointly trained adapter.

## Results

[Download the scores for Table 2](results/paper_scores.csv). Each row gives the method, benchmark, inference precision, number correct, number evaluated, and accuracy (%). Higher accuracy is better. All eight methods were evaluated on the same 250 GSM-Hard, 200 MathQA-Python, 200 GSM8K, and 132 HumanEval items, with one response per item.

On GSM-Hard in FP16, Twin solved 116 of 250 problems, equal weighting solved 114, and CAT solved 91. The base model solved 121. These comparisons use one specialist training seed.

## Experiments

- [Pilot notebooks](notebooks/pilots/) cover specialist training, adapter evaluation, and composition.
- [Baseline notebooks](notebooks/baselines/) evaluate the original six configurations on GSM-Hard, MathQA-Python, and the two retention benchmarks.
- [Extension notebook](notebooks/Run_Extension.ipynb) restores the saved training selections and runs the [setup, method construction, and evaluation scripts](code/) in order. It uses the six earlier configurations’ saved results and evaluates KnOTS–TIES and Twin.

## Reproducing the extension on Kaggle

The [original Kaggle run (version 2)](https://www.kaggle.com/code/akoumnazih/advanced-llm-knots-twin-and-project-archive?scriptVersionId=373261368) used a GPU, internet access, and the saved outputs from the pilot and baseline runs. The aggregate scores are available directly in the CSV above.

To run the extension from this repository:

1. Start a Kaggle GPU notebook with internet enabled. Attach the benchmark manifest, composition pilot output, joint adapter output, GSM-Hard item results, and comparison-input notebook from the original run. The scripts also retrieve the versioned MathQA-Python and retention notebook outputs through KaggleHub.
2. Copy the repository into `/kaggle/working/Advanced_LLM`, keeping the `code/` and `notebooks/` directories in place.
3. Run `notebooks/Run_Extension.ipynb` from a fresh copy of the source. Its setup cell writes the frozen training selections and updates the local method script before evaluation.

The extension writes its results to `/kaggle/working/Advanced_LLM/results/`.
