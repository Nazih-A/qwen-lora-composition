# Composing math and code LoRA adapters on Qwen2.5

This repository accompanies Nazih Akoum's Advanced LLMs paper. It compares equal weighting, CAT, KnOTS–TIES and Twin-style routing against the Qwen2.5-1.5B-Instruct base, both specialist adapters and a jointly trained adapter under FP16 and NF4 inference.

## Results

Open [the score table](results/paper_scores.csv) for all 64 reported accuracies with correct counts and denominators. These rows reproduce Table 2 of the paper. Benchmark sizes are 250 GSM-Hard, 200 MathQA-Python, 200 GSM8K and 132 HumanEval items. Each method generates one response per question. On FP16 GSM-Hard, equal weighting solves 114 problems, CAT solves 91, and Twin solves 116. The comparison uses one specialist training seed.

## Code and run order

- [Pilot notebooks](notebooks/pilots/) contain specialist training, adapter evaluation and composition experiments.
- [Baseline notebooks](notebooks/baselines/) contain the GSM-Hard, retention and MathQA-Python evaluations.
- [Extension notebook](notebooks/Run_Extension.ipynb) restores the version-2 pilot selections and runs [setup, method construction and evaluation](code/) in the same Python session.

For a full rerun, copy the [version-2 Kaggle notebook](https://www.kaggle.com/code/akoumnazih/advanced-llm-knots-twin-and-project-archive?scriptVersionId=373261368) with its original inputs, enable GPU and network access, and run all cells. To use the repository copy, place its code and notebooks under /kaggle/working/Advanced_LLM and use the same input mounts as the versioned run. The extension reads the six earlier configurations and evaluates the two additional merges. Input manifests, trained weights, raw generations, per-item scores and recorded package versions live in that Kaggle archive (account access required).
