# FilDeep

FilDeep: Learning Large Deformations of Elastic-Plastic Solids with Multi-Fidelity Data. Accepted in KDD 26.

## ⚙️ Installation

We recommend using **Python 3.11**.

```bash
cd Fildeep
python -m pip install -r requirements.txt
```

## 📦 Dataset

Due to its large size, the dataset should be downloaded separately from [Google Drive](https://drive.google.com/drive/folders/1x5AO2c34wxt0ZFegdhGJASKjOgEoX1Vr?usp=sharing).

After downloading and extracting the dataset, place it under:

```text
Fildeep/data/
```

Expected structure:

```text
data/
├── LF_data/
│   ├── original_strip_line/
│   ├── mould_line/
│   ├── strip_section_tiff/
│   ├── stretch_bending_params/
│   ├── unload_strip_line/
|   └── cost_time/
└── HF_data/
    ├── original_strip_line/
    ├── mould_line/
    ├── strip_section_tiff/
    ├── stretch_bending_params/
    ├── unload_strip_line/
    └── cost_time/
```

Dataset paths can be modified in:

```text
configs/config.ini
```

Default settings:

```ini
low_data_path = ./data/LF_data
high_data_path = ./data/HF_data
```

## 🗂️ Project Structure

```text
Fildeep/
├── configs/
│   └── config.ini              # running mode, data paths, and hyper-parameters
├── fildeep/
│   ├── model.py                # FilDeep and TransformerBackbone
│   ├── data.py                 # dataset loader
│   ├── geometry.py             # geometry utilities
│   └── modules/
│       ├── encoders.py         # CLE, CSE, and MPE
│       ├── processors.py       # low-fidelity processor
│       ├── attention.py        # attention modules and ACF processor
│       ├── fusion.py           # WRFE and ECFE
│       ├── decoders.py         # CLD and CSD
│       └── losses.py           # characteristic-line and cross-section losses
├── scripts/
│   ├── draw_model_graph.py
│   ├── net_summary.py
│   ├── SDF_transfer.py
│   └── iou_3d/                 # 3D IoU calculation scripts
├── checkpoints/                # saved checkpoints
├── logs/                       # training and testing logs
├── utils/
├── main.py                     # training and testing entry point
└── requirements.txt
```

## 🛠️ Configuration

All running settings are managed in:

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

Here, `mode` controls training or testing, while `mode_id` controls the checkpoint and log directory names.

## 🚀 Train

Set the following options in `configs/config.ini`:

```ini
mode = train
mode_id = 0
```

Then run:

```bash
python main.py
```

Outputs will be saved to:

```text
checkpoints/fildeep_train_<mode_id>/best.pth
logs/fildeep_train_<mode_id>/log.log
```

Due to differences in hardware, runtime environments, and random seeds, the reproduced results may vary slightly. Nevertheless, the overall trend is generally consistent: multi-fidelity learning significantly outperforms single-fidelity learning baselines (i.e., LF-only and HF-only), which supports our main experimental observation.

## 📊 Test

Set the following options in `configs/config.ini`:

```ini
mode = test
mode_id = 0
```

Make sure the checkpoint exists:

```text
checkpoints/fildeep_train_<mode_id>/best.pth
```

Then run:

```bash
python main.py
```

Testing logs and predictions will be saved to:

```text
logs/fildeep_test_<mode_id>/log.log
logs/fildeep_test_<mode_id>/unloading.csv
data/HF_data/pred_results/FilDeep/fildeep_test_<mode_id>/
```

A converted checkpoint for `mode_id = 0` is already provided and can be directly used for testing.

The test log reports the mean prediction loss, the mean distance of the last point, and the mean distance for each sample. 

Notably, to calculate the 3-Dimensional Intersection over Union, please install [Siemens NX](https://plm.sw.siemens.com/en-US/nx/).

After generating prediction results, add the prediction folder to the corresponding script under:

```text
scripts/iou_3d/
```

Then run the script using the playback function of Siemens NX.

## ✒️ Citation

If you find our work useful for your research, please consider citing our paper:

```bibtex
@inproceedings{FilDeep,
  title={{FilDeep}: Learning Large Deformations of Elastic-Plastic Solids with Multi-Fidelity Data},
  author={Tang, Jianheng and Tao, Shilong and Feng, Zhe and Sun, Haonan and Wang, Menglu and Zhu, Zhanxing and Liu, Yunhuai},
  booktitle={Proceedings of the 32nd ACM SIGKDD Conference on Knowledge Discovery and Data Mining V. 1},
  pages={2458--2469},
  year={2026}
}
```

## ✉️ Contact

If you have any questions or suggestions regarding our work, please feel free to contact us via email at [tangentheng@gmail.com](mailto:tangentheng@gmail.com).