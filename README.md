# Reproducing *Rethinking model prototyping through the MedMNIST+ dataset collection*

A partial reproduction of Doerrich et al., *Scientific Reports* 15:7669 (2025),
[doi.org/10.1038/s41598-025-92156-9](https://doi.org/10.1038/s41598-025-92156-9), on a free Kaggle GPU.
All credit for the method and the original code goes to the authors
([original repository](https://github.com/sdoerrich97/rethinking-model-prototyping-MedMNISTPlus), Apache-2.0).
Their README is kept unchanged [below](#original-readme).

## What I did

The paper benchmarks 10 models, 3 training schemes and 4 image sizes on 12 medical imaging datasets
(about 4,300 runs). I reproduced one dataset in depth: **56 runs on BreastMNIST** (breast ultrasound
images, malignant vs. normal or benign), covering all 3 training schemes at all 4 image sizes, and compared every number
with the paper's table.

- **kNN** (no training): all 10 models × 4 sizes
- **Linear probing** (only the last layer is trained) and **end-to-end** (the whole network is
  trained): ResNet-18 and DINO ViT-B/16 × 4 sizes

## Results

![Accuracy by model and image size](results/figures/fig1_accuracy_by_resolution.png)

*Our test accuracy per model, coloured by image size, in the layout of the paper's Figure 4. Black marks: the paper's mean ± std.*

| | Result |
|---|---|
| kNN, 40 runs | **36 identical to the paper**; the other 4 are off by one test image (0.64 points) |
| Linear probing, 8 runs | All within 2 points of the paper |
| End-to-end, 8 runs | 7 within 3.3 points; DINO at 64px is 5.6 points lower (single seed) |
| Best result | **90.38%**: DINO ViT-B/16 with linear probing at 224px (paper: 88.68 ± 1.09) |

**Paper claims checked on BreastMNIST:**

1. *Bigger images do not keep improving results:* **supported.** A bigger image helped in only 22 of
   42 cases (paper: 21 of 42), and ResNet-18 end-to-end was best at 28px.
2. *Cheap training on a foundation model can close the gap to full training:* **supported at
   128 and 224px.** DINO with linear probing beat both models trained end-to-end.

Limitations: one dataset, one seed (the paper used three), and two models for the trained schemes.
Details in [REPRODUCTION.md](REPRODUCTION.md#limitations).

## Where to look

| File | What's in it |
|---|---|
| [REPRODUCTION.md](REPRODUCTION.md) | The full log, step by step: scope, every code change, pilot, sweep, figures, conclusions, limitations |
| [results/README.md](results/README.md) | A guide to the evidence: result files, per-run logs, and how to check a number yourself |
| [results/raw/results.csv](results/raw/results.csv) | Every run in one table |
| [notebooks/](notebooks/) | The Kaggle notebooks for the pilot run and the full sweep |
| [scripts/](scripts/) | Data download, the sweep runner, and the plotting script |

## How to reproduce

1. Import [`notebooks/kaggle_sweep.ipynb`](notebooks/kaggle_sweep.ipynb) into Kaggle and turn on
   **GPU** and **Internet**.
2. Click **Save Version → Save & Run All**. It takes about 1.5 hours on a T4, and the results appear
   in the notebook's Output tab.
3. To re-make the figures on any computer: `pip install -r requirements-plots.txt`, then
   `python scripts/make_plots.py`.

All changes to the authors' code are marked with `[Reproduction]` comments and listed in
[REPRODUCTION.md](REPRODUCTION.md#step-1-prepare-the-code).

---

<a id="original-readme"></a>

# Rethinking model prototyping through the MedMNIST+ dataset collection @ Scientific Reports
<p align="center">
    [<a href="https://arxiv.org/abs/2404.15786">Preprint</a>]
    [<a href="https://www.nature.com/articles/s41598-025-92156-9">Publication</a>]
    [<a href="https://github.com/sdoerrich97/rethinking-model-prototyping-MedMNISTPlus/blob/main/BENCHMARK.md">Benchmark</a>]
    [<a href="#citation-">Citation</a>]
</p>

## Overview 🧠
The integration of deep learning based systems in clinical practice is often impeded by challenges rooted in limited and heterogeneous medical datasets. In addition, the field has increasingly prioritized marginal performance gains on a few, narrowly scoped benchmarks over clinical applicability, slowing down meaningful algorithmic progress. This trend often results in excessive fine-tuning of existing methods on selected datasets rather than fostering clinically relevant innovations. In response, this work introduces a comprehensive benchmark for the [MedMNIST+ dataset collection](https://zenodo.org/records/10519652), designed to diversify the evaluation landscape across several imaging modalities, anatomical regions, classification tasks and sample sizes. We systematically reassess commonly used Convolutional Neural Networks (CNNs) and Vision Transformer (ViT) architectures across distinct medical datasets, training methodologies, and input resolutions to validate and refine existing assumptions about model effectiveness and development. Our findings suggest that computationally efficient training schemes and modern foundation models offer viable alternatives to costly end-to-end training. Additionally, we observe that higher image resolutions do not consistently improve performance beyond a certain threshold. This highlights the potential benefits of using lower resolutions, particularly in prototyping stages, to reduce computational demands without sacrificing accuracy. Notably, our analysis reaffirms the competitiveness of CNNs compared to ViTs, emphasizing the importance of comprehending the intrinsic capabilities of different architectures. Finally, by establishing a standardized evaluation framework, we aim to enhance transparency, reproducibility, and comparability within the MedMNIST+ dataset collection as well as future research.

Subsequent sections outline the paper's [key contributions](#key-contributions-), showcase the [obtained results](#results-), and offer instructions on [accessing and utilizing the accompanying codebase](#getting-started-) to replicate the findings and train or evaluate your own models. The individual benchmark results for each dataset can be found in [BENCHMARK.md](https://github.com/sdoerrich97/rethinking-model-prototyping-MedMNISTPlus/blob/main/BENCHMARK.md)

## Key Contributions 🔑
- Systematic benchmarking of a wide range of commonly used models across diverse medical datasets, accounting for variations in resolutions, tasks, sample sizes, and class distributions.
- Identification of systematic strengths and weaknesses inherent in traditional models within the context of medical image classification.
- Reevaluation of prevalent assumptions with respect to model design, training schemes and input resolution requirements.
- Presentation of a solid baseline performance for MedMNIST+ and a standardized evaluation framework for assessing future model performance in medical image classification.
- Formulation of recommendations and take-aways for model development and deployment.

## Results 📊
First and foremost, the paper presents the very first solid baseline evaluation for the MedMNIST+ dataset collection. Furthermore, the findings suggest that computationally efficient training schemes and modern foundation models hold promise in bridging the gap between expensive end-to-end training and more resource-refined approaches. Contrary to prevailing assumptions, the authors observe that higher resolutions may not consistently improve performance beyond a certain threshold, advocating for the use of lower resolutions, particularly in prototyping stages, to expedite processing. Additionally, the analysis reaffirms the competitiveness of convolutional models compared to Vision Transformer (ViT)-based architectures, emphasizing the importance of understanding the intrinsic capabilities of different model architectures.

### MedMNIST+ Baseline

<p align="middle">
  <img src="assets/benchmark.png" />
</p>

Figure 1: Side-by-side comparison of the 12 2D datasets included in MedMNIST+, showcasing diverse primary data modalities and classification tasks across four image resolutions (left). Benchmark outcomes summarizing the average mean and standard deviation of accuracy
(ACC) and area under the receiver operating characteristic curve (AUC) across all datasets for all training scheme-model-image resolution combinations, derived from three independent random seeds (right).

### Potential of Computationally Efficient Training Schemes

<p align="middle">
  <img src="assets/model_ranking.png" />
</p>

Figure 2: Ranking analysis showcasing the frequency of model placements among the top-5 performers in terms of accuracy (ACC) across all training schemes and resolutions (top), for each training scheme separately (center), and for both training schemes and resolutions, respectively (bottom) across all
datasets.

### Performance Improvement Cap of Higher Resolutions

<p align="middle">
  <img src="assets/improvement_resolutions.png" />
</p>

Figure 3: Analysis of model performance (ACC) improvement with increasing input resolution across all $12$ datasets. The figure illustrates the frequency of performance enhancements as input resolutions progress from $28 \times 28$ to $64 \times 64$, $64 \times 64$ to $128 \times 128$, and $128 \times 128$ to $224 \times 224$, encompassing all models and training schemes. Each bar signifies for how many datasets the model performance, in terms of the mean accuracy across the three random seeds, is superior at the next higher resolution compared to the preceding lower one, with a maximum of 12 improvements per transition.

### Competitiveness of CNNs compared to ViTs

<p align="middle">
  <img src="assets/cnns_vs_vits.png" />
</p>

Figure 4: Illustrating the accuracy (ACC) distributions exhibited by each model averaged across all 12 datasets, delineated by training scheme (subplots) and input resolution (color coded) (left). Percentile statistics for each model performance in terms of averaged accuracy (ACC) across all training schemes and input resolutions across all 12 datasets (right).

### Significant Pair-Wise Model Performance Differences

<p align="middle">
  <img src="assets/pairwise_significant_differences.png" />
</p>

Figure 5: llustration of pair-wise significant differences between model performance in terms of averaged accuracy across all training schemes, input resolutions, and all 12 datasets using the results of the pair-wise Wilcoxon signed-rank tests with a Bonferroni correction (adjusted significance level of p < 0.0011). (_Green Diamond_: significant difference favoring the model in the row, _Green Trophy_ : significant difference favoring the model in the column, _Red Cross_ : no significant difference).

## Getting Started 🚀
### Project Structure
- [`config.yaml`](https://github.com/sdoerrich97/rethinking-model-prototyping-MedMNISTPlus/blob/main/config.yaml): Training and evaluation configuration
- [`environment.yaml`](https://github.com/sdoerrich97/rethinking-model-prototyping-MedMNISTPlus/blob/main/environment.yaml): Package Requirements
- [`evaluate.py`](https://github.com/sdoerrich97/rethinking-model-prototyping-MedMNISTPlus/blob/main/evaluate.py): Evaluation script
- [`feature_extraction.py`](https://github.com/sdoerrich97/rethinking-model-prototyping-MedMNISTPlus/blob/main/feature_extraction.py): Feature embedding extractor
- [`main.py`](https://github.com/sdoerrich97/rethinking-model-prototyping-MedMNISTPlus/blob/main/main.py): Main script
- [`train.py`](https://github.com/sdoerrich97/rethinking-model-prototyping-MedMNISTPlus/blob/main/train.py): Training script
- [`utils.py`](https://github.com/sdoerrich97/rethinking-model-prototyping-MedMNISTPlus/blob/main/utils.py): Helper functions

### Installation and Requirements
#### Clone this Repository:
To clone this repository to your local machine, use the following command:
```
git clone https://github.com/sdoerrich97/rethinking-model-prototyping-MedMNISTPlus.git
```

#### Set up a Python Environment Using Conda (Recommended) 
If you don't have Conda installed, you can download and install it from [here](https://conda.io/projects/conda/en/latest/index.html).
Once Conda is installed, create a Conda environment with Python 3 (>= 3.11) in your terminal:
```
conda create --name rethinkingPrototyping python=3.11
```
Of course, you can use a standard Python distribution as well.

#### Install Required Packages From the Terminal Using Conda (Recommended)
All required packages are listed in [`environment.yaml`](https://github.com/sdoerrich97/rethinking-model-prototyping-MedMNISTPlus/blob/main/environment.yaml).

Activate your Conda environment in your terminal:
```
conda activate rethinkingPrototyping
```

Once Conda is activated, install PyTorch depending on your system's configuration. For example for Linux using Conda and CUDA 12.1 use the following command. For all other configurations refer to the official [PyTorch documentation](https://pytorch.org/):
```
conda install pytorch torchvision torchaudio pytorch-cuda=12.1 -c pytorch -c nvidia
```

Install required Python packages via Conda:
```
conda install fastai::timm
conda install anaconda::scikit-learn
```

Additionally, navigate to your newly created Conda environment within your Conda install and install the remaining Python Packages from [PyPI](https://pypi.org/):
```
cd ../miniconda3/envs/rethinkingPrototyping/Scripts
pip install medmnist
```

If you use a standard Python distribution instead, you need to adjust the installation steps accordingly.

### Quick Start
Once all requirements are installed, make sure the Conda environment is active and navigate to the project directory:
```
cd ../rethinking-model-prototyping-MedMNISTPlus
```

You can adjust the parameters and hyperparameters of each training/evaluation run within your copy of [`config.yaml`](https://github.com/sdoerrich97/rethinking-model-prototyping-MedMNISTPlus/blob/main/config.yaml). These are
```
# Fixed Parameters
data_path: # Where the dataset is stored (' ')
output_path: # Where the trained model shall be stored. (' ')
epochs: # How many epochs to train for. (100)
learning_rate: # Learning rate (0.0001)
batch_size: # Batch size for the training. (64)
batch_size_eval: # Batch size for the evaluation. (256)
device: # Which device to run the computations on. ('cuda:0')

# Modifiable Parameters
dataset: # Which dataset to use. ('bloodmnist', 'breastmnist', 'chestmnist', 'dermamnist', 'octmnist', 'organamnist', 'organcmnist', 'organsmnist', 'pathmnist', 'pneumoniamnist', 'retinamnist', 'tissuemnist')
img_size: # Height and width of the input image. (28, 64, 128, 224)
training_procedure: # Which training procedure to use. ('endToEnd', 'linearProbing', 'kNN')
architecture: # Which model to use. ('vgg16', 'alexnet', 'resnet18', 'densenet121', 'efficientnet_b4', 'vit_base_patch16_224', 'vit_base_patch16_clip_224', 'eva02_base_patch16_clip_224', 'vit_base_patch16_224.dino', 'samvit_base_patch16')
k: # Number of neighbors for the kNN.
seed: # Seed for random operations for reproducibility. (9930641, 115149041, 252139603)
```

Once the config file is all set, you can run a combined training and evaluation run using:
```
python main.py --config_file './config.yaml'
```

Additionally, you can adjust the _#Modifiable Parameters_ (not the  _#Fixed Parameters_!) on the fly, using for example:
```
python main.py --config_file './config.yaml' --dataset 'bloodmnist' --img_size 224 --training_procedure 'endToEnd' --architecture 'vgg16' --seed 9930641
```

If you only want to run either training or evaluation, you can run the respective scripts independently:
```
python train.py --config_file './config.yaml'
python evaluate.py --config_file './config.yaml'
```

Lastly, you can use [`feature_extraction.py`](https://github.com/sdoerrich97/rethinking-model-prototyping-MedMNISTPlus/blob/main/feature_extraction.py) to extract the latent embeddings of all used models before the classification head:
```
python feature_extraction.py --data_path '<DATAPATH>' --output_path '<OUTPUTPATH>'
```
Please replace `<DATAPATH>` and `<OUTPUTPATH>` with the respective paths to your files.

You will find all parameters (model architectures, number of epochs, learning rate, etc.) we used for our benchmark within the provided [`config.yaml`](https://github.com/sdoerrich97/rethinking-model-prototyping-MedMNISTPlus/blob/main/config.yaml) in case you want to reproduce our results. If you want to use our evaluation framework for your own models and datasets, you only need to adjust the config-file, respectively.

# Citation 📖
If you find this work useful in your research, please consider citing our paper:
- [Publication](https://www.nature.com/articles/s41598-025-92156-9)
- [Preprint](https://arxiv.org/abs/2404.15786)

```
@article{doerrich2025rethinking,
author={Doerrich, Sebastian
and {Di Salvo}, Francesco
and Brockmann, Julius
and Ledig, Christian},
title={Rethinking model prototyping through the MedMNIST+ dataset collection},
journal={Scientific Reports},
year={2025},
month={Mar},
day={05},
volume={15},
number={1},
pages={7669},
issn={2045-2322},
doi={10.1038/s41598-025-92156-9},
url={https://doi.org/10.1038/s41598-025-92156-9}
}
```
