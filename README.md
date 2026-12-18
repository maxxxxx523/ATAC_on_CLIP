> [!IMPORTANT]
> **复现声明 / Reproduction notice**
>
> 本仓库是对论文 **ATAC: Augmentation-Based Test-Time Adversarial Correction for CLIP** 的独立复现，**不是原作者的官方仓库**。原论文、原始方法及相关成果归原作者所有。
>
> **原作者 / Original authors:** [Linxiang Su](https://arxiv.org/search/?query=Linxiang+Su&searchtype=author) and [András Balogh](https://arxiv.org/search/?query=Andr%C3%A1s+Balogh&searchtype=author)
>
> This repository is an independent reproduction of the paper and is not the original authors' official repository. All credit for the original work belongs to its authors.

# ATAC: Augmentation-Based Test-Time Adversarial Correction for CLIP
This repository reproduces the work accepted at the CVPR 2026 AdvML workshop:

ATAC: Augmentation-Based Test-Time Adversarial Correction for CLIP


<p align="center">
  <img src="figures/pipeline.png" width="100%" />
</p>

## Requirements
Create a virtual environment
`conda create -n ATAC python=3.12.8`

Then install required packages
`pip install -r requirements.txt`



## Data
Data should be downloaded automatically, but incase there's any error, 

all data can be downloaded [here](https://huggingface.co/datasets/slxhere/ATAC/tree/main)

Put the downloaded and unziped files in data/ folder.

## Run ATAC

### Quick Demo
Simply run `python run.py` for a quick demo


### Options
```
        "python", "my_code/atac.py",
        "--batch_size", "8",            batch size
        "--max_batches", "200",                         
                                        max batches used for evaluation, set large value for full dataset evaluation
        "--test_set",  'cifar10','cifar100','STL10',
                                        datasets to test on
        "--test_attack_type", "pgd",    
        "--test_eps", "4",
        "--test_numsteps", "10",
        "--test_stepsize", "1",
        "--outdir", "demo",
        "--seed", "1",
        "--tau", "0.85",                gating threshold
        "--alpha", "7",                 step size
```

### Local classification with ATAC

The local evaluation scripts use the Hugging Face CLIP ViT-B/32 checkpoint in
`VIT_b32/` and support both Flowers102 in `datasets/102flowers/` and the
CIFAR-100 archive already copied to `cifar-100/`. Install the dependencies
from the repository root first:

```powershell
pip install -r requirements.txt
cd VIT_b32
```

Commands below are single-line so they can be pasted directly into
PowerShell. Do not use `\` as a continuation character in PowerShell.

#### Clean classification

Flowers102 remains the default. Evaluate a small validation subset:

```powershell
python classify_clean.py --split val --limit 64 --batch-size 16 --device cuda --top-k 5
```

Evaluate the complete test set:

```powershell
python classify_clean.py --split test --batch-size 64 --device cuda --top-k 5 --output-dir outputs
```

Evaluate the complete CIFAR-100 test set (10,000 images):

```powershell
python classify_clean.py --dataset cifar100 --split test --batch-size 64 --device cuda --top-k 5
```

The local CIFAR-100 reader uses fine labels (100 classes), reads the original
`train`, `test`, and `meta` files without downloading anything, and turns the
underscore class names from `meta` into readable names such as
`aquarium fish`. `--dataset` also accepts spellings such as `cifar-100` and
`CIFAR100`.

#### Attack evaluation with ATAC

Run a quick ATAC-protected PGD evaluation on a validation subset:

```powershell
python classify_attack.py --split val --limit 64 --batch-size 16 --device cuda --epsilon 4/255 --alpha 1/255 --steps 10 --restarts 1 --tau 0.85 --atac-strength 7 --output-dir outputs
```

Run the complete test-set evaluation:

```powershell
python classify_attack.py --split test --batch-size 16 --device cuda --epsilon 4/255 --alpha 1/255 --steps 10 --restarts 1 --tau 0.85 --atac-strength 7 --output-dir outputs
```

Run PGD and ATAC on the complete CIFAR-100 test set:

```powershell
python classify_attack.py --dataset cifar100 --split test --batch-size 16 --device cuda --epsilon 4/255 --alpha 1/255 --steps 10 --restarts 1 --tau 0.85 --atac-strength 7 --output-dir outputs
```

CIFAR-100 provides `train` and `test` splits; Flowers102 additionally provides
`val`. Unless `--prompt-template` is supplied, the scripts automatically use
the matching default prompt for the selected dataset.

The CIFAR-100 test split contains 10,000 images. Both scripts evaluate the full
selected split by default. `--limit 64` is only a smoke-test option that limits
evaluation to the first 64 images; for example:

```powershell
python classify_clean.py --dataset cifar100 --split test --limit 64 --batch-size 16 --device cuda
```

PGD generates adversarial images against the undefended classifier. ATAC is
then applied as a runtime correction to both clean and adversarial images.
Here `--alpha` is the PGD step size, `--tau` is the ATAC directional
consistency threshold, and `--atac-strength` is the counter-attack strength.
The defaults reproduce the experimental setup reported in Sec. 5.1 of the
paper:

| Parameter | Default | Paper setting |
|---|---:|---|
| `--epsilon` | `4/255` | PGD `L∞` perturbation budget `ε = 4/255` |
| `--alpha` | `1/255` | PGD step size `γ = 1/255` |
| `--steps` | `10` | PGD steps `T = 10` |
| `--restarts` | `1` | One random start |
| random start | enabled | PGD with random start |
| `--tau` | `0.85` | ATAC cosine-consistency threshold `τ* = 0.85` |
| `--atac-strength` | `7` | ATAC correction step size `α = 7` |

ATAC always uses the paper's five fixed views: horizontal flip and rotations
of `±15°` and `±30°`.

Use `--no-atac` to reproduce the undefended-only evaluation:

```powershell
python classify_attack.py --split test --device cuda --epsilon 4/255 --alpha 1/255 --steps 10 --no-atac
```

Use `--device cpu` when CUDA is unavailable. Add `--output-json path.json` to
also write the final metrics to a specific file. Run
`python classify_clean.py --help` or `python classify_attack.py --help` to see
all options.

Both `classify_clean.py` and `classify_attack.py` create a timestamped run
directory under `VIT_b32/outputs/` by default. `--output-dir` changes the root
directory. Each run stores:

- `run.log`: readable start, per-batch progress, and final summary.
- `history.jsonl`: one machine-readable record per evaluated batch.
- `config.json` and `metrics.json`: full configuration and final results.
- `evaluation_curves.png`: cumulative accuracy, loss, attack-success, and
  ATAC curves.
- Confusion matrices as count CSV, row-normalized CSV, and PNG heatmaps. Clean
  evaluation produces one matrix; attack evaluation produces clean and
  adversarial matrices, plus clean-ATAC and adversarial-ATAC matrices when
  ATAC is enabled.

The scripts perform zero-shot evaluation rather than parameter training, so
the history and curves advance by evaluated batch instead of training epoch.
The confusion matrices cover the selected dataset and split, defaulting to the
Flowers102 test set when `--dataset` is omitted.


### Citation

If you find our work is helpful in your research, please consider citing our paper 😽:

```
@misc{su2025atacaugmentationbasedtesttimeadversarial,
      title={ATAC: Augmentation-Based Test-Time Adversarial Correction for CLIP}, 
      author={Linxiang Su and András Balogh},
      year={2025},
      eprint={2511.17362},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2511.17362}, 
}
```
