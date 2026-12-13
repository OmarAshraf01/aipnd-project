# Custom image classifier, flower types

A flower classifier built in PyTorch for Udacity's AI Programming with Python nanodegree. A notebook trains it, then two scripts use it from the command line.

The dataset is the 102-category flower set. The network is a pretrained VGG16 with its classifier replaced, trained for a few epochs on a GPU, then saved to a checkpoint.

## Results

The notebook run in this repo reaches 0.751 accuracy on the test set after six epochs.

## What is in here

- `Image Classifier Project.ipynb` - the training notebook: loading, transforms, the classifier, training and validation loops, checkpoint save and load, inference
- `train.py` - trains a new model and saves a checkpoint
- `predict.py` - loads a checkpoint and prints the top K classes for an image
- `cat_to_name.json` - category id to flower name
- `assets/` - a couple of images used in the notebook

## Training

```
python train.py --data_dir flowers --save_dir checkpoint.pth --arch vgg16 --learning_rate 0.001 --hidden_units 500 --epochs 6 --device cuda
```

`--arch` accepts `vgg16` or `densenet121`. `--device` accepts `cuda` or `cpu`.

## Predicting

```
python predict.py --img_path flowers/test/1/image_06743.jpg --checkpoint checkpoint.pth --top_k 5 --category_names cat_to_name.json --device cuda
```

## Note

The project brief and the starter notebook are Udacity's. The classifier, the training loop and the two scripts are mine. No license is asserted over the course material.
