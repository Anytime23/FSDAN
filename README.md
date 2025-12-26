# Frequency-Spatial Fusion for Efficient Image Super-Resolution: A Lightweight Distillation Attention Approach

## Environment in our experiments
[python 3.10]

[Ubuntu 20.04]

[BasicSR 1.4.2](https://github.com/XPixelGroup/BasicSR)

[PyTorch 2.4.0, CUDA 12.4](https://pytorch.org/get-started/previous-versions/)

### Installation
```
git clone https://github.com/Anytime23/FSDAN.git
conda create -n FSDAN python=3.10
pip install torch==2.4.0 torchvision==0.19.0 torchaudio==2.4.0 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
python setup.py develop
```

## How To Test
· Refer to ./options/test for the configuration file of the model to be tested and prepare the testing data.  

· The pre-trained models have been palced in ./experiments/pretrained_models/  

· Then run the follwing codes (taking FSDAN_x4.pth as an example):  

```
python basicsr/test.py -opt options/test/test_FSDAN_x4.yml
```
The testing results will be saved in the ./results folder.

## How To Train
· Refer to ./options/train for the configuration file of the model to train.  

· Preparation of training data can refer to this page. All datasets can be downloaded at the official website.  

· Note that the default training dataset is based on lmdb, refer to [docs in BasicSR](https://github.com/XPixelGroup/BasicSR/blob/master/docs/DatasetPreparation.md) to learn how to generate the training datasets.  

· The training command is like  
```
python basicsr/train.py -opt options/train/train_FSDAN_x4.yml
```
For more training commands and details, please check the docs in [BasicSR](https://github.com/XPixelGroup/BasicSR)  

## Model Complexity
· The network structure of FSDAN is palced at ./basicsr/archs/FSDAN_arch.py

· We adopt thop tool to calculate model complexity, see ./basicsr/archs/model_complexity.py


## Acknowledgement
This code is based on [BasicSR](https://github.com/XPixelGroup/BasicSR) toolbox. Thanks for the awesome work.

