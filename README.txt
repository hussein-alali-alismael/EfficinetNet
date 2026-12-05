# Tomato Leaf Disease Classification with EfficientNetB0

This project uses transfer learning to classify tomato leaf images into four
categories. It uses an ImageNet-pretrained EfficientNetB0 feature extractor
with a custom classification head, implemented in TensorFlow/Keras.

## Classes

- `Tomato_Bacterial_spot`
- `Tomato_Early_blight`
- `Tomato_healthy`
- `Tomato_Late_blight`

## Project files

- `pre.ipynb` - loads the image dataset, trains and evaluates the model, plots
  training curves, and saves the trained model.
- `visualize.ipynb` - contains saved experiment output and visualizations.
- `req.txt` - Python package requirements.
- `PlantVillage A/` - local dataset directory; excluded from Git by
  `.gitignore`.
- `efficientnet_model.h5` - generated model artifact; excluded from Git by
  `.gitignore`.

The dataset is not included in this repository. The training notebook refers
to the PlantVillage dataset on Kaggle:
https://www.kaggle.com/datasets/emmarex/plantdisease

Download and organize the four selected classes into the following structure
before running the notebook:

```text
PlantVillage A/
├── train/
│   ├── Tomato_Bacterial_spot/
│   ├── Tomato_Early_blight/
│   ├── Tomato_healthy/
│   └── Tomato_Late_blight/
├── val/
│   └── (the same four class folders)
└── test/
    └── (the same four class folders)
```

Each class folder should contain images for that split. The notebook requires
all three splits and uses the class names in the order listed above.

## Requirements and setup

Use a Python version supported by TensorFlow 2.20. The project's local
environment was created with Python 3.13.

From the project directory, create and activate a virtual environment, then
install the listed dependencies:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r req.txt
```

If PowerShell prevents environment activation, use the Python executable in
`.venv\Scripts\` directly or follow your organization's PowerShell policy.

## Train and evaluate

Start JupyterLab and open `pre.ipynb`:

```powershell
jupyter lab
```

Run the notebook cells in order. The notebook:

1. Loads images from the `train`, `val`, and `test` directories and resizes
   them to 224 x 224 pixels (batch size 32).
2. Loads EfficientNetB0 with ImageNet weights and freezes its convolutional
   base.
3. Adds global average pooling, a 256-unit ReLU layer, dropout (0.3), and a
   four-class softmax output.
4. Trains for up to five epochs with Adam and uses early stopping and
   learning-rate reduction callbacks.
5. Evaluates the model on the test split and saves it as
   `efficientnet_model.h5`.

The training notebook contains a recorded test accuracy of **96.54%** from one
run. Results can vary with the data, environment, and training run.

## GitHub notes

The dataset is excluded from Git because it can be large and is not bundled
with the project. The generated HDF5 model is also excluded: the local file is
approximately 209 MB, which exceeds GitHub's 100 MB per-file limit for regular
Git pushes. If you want to publish the model, use Git LFS or attach it to a
release rather than committing it as a regular Git file.

Check the dataset's terms and attribution requirements before redistributing
the data or a trained model.