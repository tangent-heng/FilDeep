# FilDeep

This is the implementation of **FilDeep: Learning Large Deformations of Elastic-Plastic Solids with Multi-Fidelity Data**.

FilDeep is a fidelity-based deep learning framework for predicting large deformations of elastic-plastic solids. The code follows the naming used in the paper, including shared encoders, low-fidelity and high-fidelity processors, attention-enabled cross-fidelity modules, and shared decoders.

## Installation Guide

We recommend using Python 3.11.

Create and activate a virtual environment inside the `Fildeep` project:

```powershell
cd Fildeep
```

Install the required packages:

```powershell
python -m pip install -r requirements.txt
```

## Dataset

Due to the large size of the constructed dataset, it should be downloaded separately and placed under the `data` folder of this project.

The reference dataset can be downloaded from [Google Drive](https://drive.google.com/drive/folders/1x5AO2c34wxt0ZFegdhGJASKjOgEoX1Vr?usp=sharing).

After downloading, extract the dataset and place it under:

```text
Fildeep/data/
```

When running commands from the project root, the data folder should also be accessible as:

```text
./data/
```

Expected dataset structure:

```text
Fildeep/
  data/
    LF_data/
      original_strip_line/
      mould_line/
      strip_section_tiff/
      stretch_bending_params/
      unload_strip_line/
    HF_data/
      original_strip_line/
      mould_line/
      strip_section_tiff/
      stretch_bending_params/
      unload_strip_line/
```

The dataset paths are configured in:

```text
configs/config.ini
```

Default data path settings:

```ini
low_data_path = ./data/LF_data
high_data_path = ./data/HF_data
```

## Project Structure

```text
Fildeep/
  configs/
    config.ini
  fildeep/
    model.py
    data.py
    geometry.py
    modules/
      attention.py
      decoders.py
      encoders.py
      fusion.py
      losses.py
      processors.py
  scripts/
    draw_model_graph.py
    net_summary.py
    SDF_transfer.py
    iou_3d/
  utils/
  checkpoints/
  logs/
  main.py
  requirements.txt
```

Main files:

- `main.py`: training and testing entry point.
- `configs/config.ini`: configuration file for mode, id, paths, and hyper-parameters.
- `fildeep/model.py`: `FilDeep` and `TransformerBackbone`.
- `fildeep/modules/encoders.py`: `CLE`, `CSE`, and `MPE`.
- `fildeep/modules/fusion.py`: `WRFE` and `ECFE`.
- `fildeep/modules/processors.py`: low-fidelity Transformer processor.
- `fildeep/modules/attention.py`: attention modules and ACF high-fidelity processor.
- `fildeep/modules/decoders.py`: `CLD` and `CSD`.
- `fildeep/modules/losses.py`: characteristic-line and cross-section losses.
- `fildeep/data.py`: dataset loader.

## Configuration

The hyper-parameters and run settings are summarized in:

```text
configs/config.ini
```

Important options:

```ini
[settings]
mode = test
mode_id = 0
device_id = 0

low_data_path = ./data/LF_data
high_data_path = ./data/HF_data
checkpoints_path = ./checkpoints
logs_path = ./logs

[hyper_parameters]
epochs = 1000
train_batch_size = 15
eval_batch_size = 10
test_batch_size = 10
high_lr_p = 0.001
```

`mode` controls whether the program trains or tests. `mode_id` controls checkpoint and log folder names.

## Train

Before training, modify `configs/config.ini`:

```ini
mode = train
mode_id = 0
```

Then run from the project root:

```powershell
cd Fildeep
python main.py
```

Training outputs are saved according to `mode_id`:

```text
checkpoints/fildeep_train_<mode_id>/best.pth
logs/fildeep_train_<mode_id>/log.log
```

For example, when `mode_id = 0`, the best checkpoint is saved to:

```text
checkpoints/fildeep_train_0/best.pth
```

## Test

Before testing, modify `configs/config.ini`:

```ini
mode = test
mode_id = 0
```

The corresponding checkpoint must exist:

```text
checkpoints/fildeep_train_<mode_id>/best.pth
```

Then run:

```powershell
cd Fildeep
python main.py
```

Testing outputs are saved to:

```text
logs/fildeep_test_<mode_id>/log.log
logs/fildeep_test_<mode_id>/unloading.csv
```

Prediction files are saved to:

```text
data/HF_data/pred_results/FilDeep/fildeep_test_<mode_id>/
```

The test log reports the mean prediction loss, the mean distance of the last point, and the mean distance for each sample.

## Existing Checkpoint

A converted checkpoint is already prepared for `mode_id = 0`:

```text
checkpoints/fildeep_train_0/best.pth
```

You can directly test it by setting:

```ini
mode = test
mode_id = 0
```

and running:

```powershell
cd Fildeep
python main.py
```

## TensorBoard

The current `main.py` writes text logs to:

```text
logs/fildeep_train_<mode_id>/log.log
logs/fildeep_test_<mode_id>/log.log
```

If TensorBoard logging is enabled in future experiments, logs can be visualized with:

```powershell
tensorboard --logdir .\logs --port 9999
```

Then open:

```text
http://localhost:9999
```

## 3D IoU

If you want to further calculate the 3-Dimensional Intersection over Union (3D IoU), you need to install [Siemens NX](https://plm.sw.siemens.com/en-US/nx/).

After generating prediction results, add the prediction result folder to the corresponding script under:

```text
scripts/iou_3d/
```

Then run the script using the playback function of Siemens NX.

## Citation

If you find this project useful, please cite:

```text
FilDeep: Learning Large Deformations of Elastic-Plastic Solids with Multi-Fidelity Data
```
