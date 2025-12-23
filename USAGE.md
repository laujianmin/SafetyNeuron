conda activate nips25



## Data Preparation
The datasets used in our experiments can be downloaded with scripts in `scripts/data`. You can also add your datasets by converting the format to a unified format. Details can be found in `scripts/data/reformat_datasets.py`.
```
scripts/data/prepare_train_data.sh
scripts/data/prepare_eval_data.sh
```


## Model Alignment

Our code to fine-tune model is stored in the `src/training` folder. You can also use the following scripts to obtain the models we used in paper.

``` bash
bash scripts/training/finetune_lora_with_accelerate.sh
bash scripts/training/dpo.sh
```


### Compute Change Scores

Our implementation of *Generation-Time Activation Contrasting* is in `src/activation_processor.py`. You can use the following script to compute and save the *change scores* and *neuron ranks*.

``` bash
bash scripts/safety_neuron/get_change_scores.sh
```


### Evaluation

Code of this part is stored in the `src/eval` folder. 

You can use the following script to evaluate the results of dynamic activation patching

```bash
bash scripts/eval/codex_humaneval.sh
```