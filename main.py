import logging
import os
import random
import time
from configparser import ConfigParser

import numpy as np
import pandas as pd
import torch
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader

from fildeep.data import FilDeepDataset
from fildeep.geometry import diff_recover
from fildeep.model import FilDeep
from fildeep.modules.losses import characteristic_line_loss, cross_section_loss

CHECKPOINT_NAME = "best.pth"


def resolve_data_root(path_text):
    if os.path.exists(path_text):
        return path_text
    raise FileNotFoundError(f"Dataset path does not exist: {path_text}")


def make_run_name(mode, mode_id):
    return f"fildeep_{mode}_{mode_id}"


def checkpoint_dir(checkpoints_path, mode_id):
    return os.path.join(checkpoints_path, f"fildeep_train_{mode_id}")


def checkpoint_path(checkpoints_path, mode_id):
    return os.path.join(checkpoint_dir(checkpoints_path, mode_id), CHECKPOINT_NAME)


def configure_logging(logs_path, run_name):
    log_dir = os.path.join(logs_path, run_name)
    os.makedirs(log_dir, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(name)-12s %(levelname)-8s %(message)s",
        datefmt="%m-%d %H:%M",
        filename=os.path.join(log_dir, "log.log"),
        filemode="w",
        force=True,
    )
    return log_dir


def make_dataset(data_root, mode, ratios, is_high=False):
    return FilDeepDataset(
        strip_path=os.path.join(data_root, "original_strip_line"),
        mold_path=os.path.join(data_root, "mould_line"),
        section_path=os.path.join(data_root, "strip_section_tiff"),
        params_path=os.path.join(data_root, "stretch_bending_params"),
        unload_path=os.path.join(data_root, "unload_strip_line"),
        mode=mode,
        start_data_ratio=ratios["start"],
        train_data_ratio=ratios["train"],
        eval_data_ratio=ratios["eval"],
        is_high=is_high,
    )


def move_batch_to_device(batch, device):
    return [item.to(device) for item in batch]


def coordinate_weights(dataset):
    return [
        dataset.scale_factor_for_unload[i] - dataset.scale_factor_for_unload[i + 3]
        for i in range(3)
    ]


def train_one_epoch(model, loader, optimizer, device, weights, fidelity):
    model.train()
    total_line_loss = 0.0
    total_section_loss = 0.0

    for batch in loader:
        strip, mold, section, params, unloaded_strip = move_batch_to_device(batch, device)
        optimizer.zero_grad()

        if fidelity:
            predicted_strip = model(strip, mold, section, params, fidelity=True)
            loss = characteristic_line_loss(unloaded_strip, predicted_strip, weights)
            section_loss = torch.zeros((), device=device)
        else:
            recovered_section, predicted_strip = model(strip, mold, section, params, fidelity=False)
            line_loss = characteristic_line_loss(unloaded_strip, predicted_strip, weights)
            section_loss = cross_section_loss(section, recovered_section)
            loss = line_loss + section_loss

        loss.backward()
        optimizer.step()
        total_line_loss += float(loss.detach().cpu())
        total_section_loss += float(section_loss.detach().cpu())

    count = max(len(loader), 1)
    return total_line_loss / count, total_section_loss / count


@torch.no_grad()
def evaluate(model, loader, device, weights, fidelity):
    model.eval()
    total_loss = 0.0
    for batch in loader:
        strip, mold, section, params, unloaded_strip = move_batch_to_device(batch, device)
        if fidelity:
            predicted_strip = model(strip, mold, section, params, fidelity=True)
        else:
            _, predicted_strip = model(strip, mold, section, params, fidelity=False)
        loss = characteristic_line_loss(unloaded_strip, predicted_strip, weights)
        total_loss += float(loss.detach().cpu())
    return total_loss / max(len(loader), 1)


def train(
    low_train_dataset,
    low_eval_dataset,
    high_train_dataset,
    high_eval_dataset,
    device,
    exp_name,
):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    low_train_loader = DataLoader(
        low_train_dataset,
        batch_size=train_batch_size,
        shuffle=True,
        num_workers=num_workers,
    )
    low_eval_loader = DataLoader(
        low_eval_dataset,
        batch_size=eval_batch_size,
        num_workers=num_workers,
    )
    high_train_loader = DataLoader(
        high_train_dataset,
        batch_size=high_train_batch_size,
        shuffle=True,
        num_workers=num_workers,
    )
    high_eval_loader = DataLoader(
        high_eval_dataset,
        batch_size=high_eval_batch_size,
        num_workers=num_workers,
    )

    model = FilDeep().to(device)
    optimizer = Adam(
        model.parameters(),
        lr=high_lr_p,
        weight_decay=high_weight_decay_p,
    )
    scheduler = CosineAnnealingLR(
        optimizer,
        T_max=epochs,
        eta_min=high_lr_p / high_lr_p_min,
    )

    save_dir = checkpoint_dir(checkpoints_path, mode_id)
    os.makedirs(save_dir, exist_ok=True)
    best_eval_loss = float("inf")
    start_time = time.time()

    low_weights = coordinate_weights(low_train_dataset)
    high_weights = coordinate_weights(high_train_dataset)
    for epoch in range(epochs):
        low_train_loss, low_section_loss = train_one_epoch(
            model, low_train_loader, optimizer, device, low_weights, fidelity=False
        )
        high_train_loss, _ = train_one_epoch(
            model, high_train_loader, optimizer, device, high_weights, fidelity=True
        )
        low_eval_loss = evaluate(model, low_eval_loader, device, low_weights, fidelity=False)
        high_eval_loss = evaluate(model, high_eval_loader, device, high_weights, fidelity=True)
        scheduler.step()

        logging.info(
            "epoch=%s low_train=%.8f low_section=%.8f low_eval=%.8f "
            "high_train=%.8f high_eval=%.8f",
            epoch,
            low_train_loss,
            low_section_loss,
            low_eval_loss,
            high_train_loss,
            high_eval_loss,
        )

        if high_eval_loss < best_eval_loss:
            best_eval_loss = high_eval_loss
            checkpoint_save_path = os.path.join(save_dir, CHECKPOINT_NAME)
            torch.save(model.state_dict(), checkpoint_save_path)
            logging.info("checkpoint saved: %s eval_loss=%.8f", checkpoint_save_path, best_eval_loss)

    if is_require_finetuning:
        finetuning_optimizer = Adam(
            model.parameters(),
            lr=lr_p,
            weight_decay=weight_decay_p,
        )
        finetuning_scheduler = CosineAnnealingLR(
            finetuning_optimizer,
            T_max=finetuning_epoch,
            eta_min=lr_p / lr_p_decay_min,
        )

        for epoch in range(finetuning_epoch):
            high_train_loss, _ = train_one_epoch(
                model,
                high_train_loader,
                finetuning_optimizer,
                device,
                high_weights,
                fidelity=True,
            )
            high_eval_loss = evaluate(
                model,
                high_eval_loader,
                device,
                high_weights,
                fidelity=True,
            )
            finetuning_scheduler.step()

            logging.info(
                "finetuning_epoch=%s high_train=%.8f high_eval=%.8f",
                epochs + epoch,
                high_train_loss,
                high_eval_loss,
            )

            if high_eval_loss < best_eval_loss:
                best_eval_loss = high_eval_loss
                checkpoint_save_path = os.path.join(save_dir, CHECKPOINT_NAME)
                torch.save(model.state_dict(), checkpoint_save_path)
                logging.info(
                    "finetuning checkpoint saved: %s eval_loss=%.8f",
                    checkpoint_save_path,
                    best_eval_loss,
                )

    logging.info("training finished in %.2fs", time.time() - start_time)
    logging.info("best high eval loss: %.8f", best_eval_loss)
    print(f"Training finished. exp_name={exp_name} checkpoint={os.path.join(save_dir, CHECKPOINT_NAME)}")


@torch.no_grad()
def test(data_path, test_dataset, device, exp_name, logs_save_path):
    test_loader = DataLoader(
        test_dataset,
        batch_size=test_batch_size,
        num_workers=num_workers,
    )

    model = FilDeep().to(device)
    checkpoint_load_name = exp_name.replace("test", "train")
    ckpt = os.path.join(checkpoints_path, checkpoint_load_name, CHECKPOINT_NAME)
    model.load_state_dict(torch.load(ckpt, map_location=device), strict=True)
    model.eval()

    weights = coordinate_weights(test_dataset)
    predictions = []
    mean_test_loss = 0.0
    for batch in test_loader:
        strip, mold, section, params, unloaded_strip = move_batch_to_device(batch, device)
        predicted_strip = model(strip, mold, section, params, fidelity=True)
        loss = characteristic_line_loss(unloaded_strip, predicted_strip, weights)
        mean_test_loss += float(loss.detach().cpu())
        predictions.append(predicted_strip.cpu().numpy())

    mean_test_loss /= max(len(test_loader), 1)
    logging.info("Test Loss")
    logging.info("mean loss for pred unloaded strip: %s", mean_test_loss)
    logging.info("")

    predicted = np.concatenate(predictions, axis=0)
    for axis in range(3):
        predicted[:, axis, :] = (
            predicted[:, axis, :] * weights[axis]
            + test_dataset.scale_factor_for_unload[axis + 3]
        )

    result_root = os.path.join(
        data_path,
        "pred_results",
        "FilDeep",
        exp_name,
        "pred_unloaded_strip_line",
    )
    os.makedirs(result_root, exist_ok=True)
    rows = []
    mean_last = 0.0
    mean_each = 0.0
    max_last = 0.0
    max_each = 0.0
    min_last = float("inf")
    min_each = float("inf")

    for index in range(predicted.shape[0]):
        pred_points = diff_recover(predicted[index].T)
        gt_points = FilDeepDataset.read_2d_array_from_txt(test_dataset.unload_line_paths[index])
        distance = np.sqrt(np.sum((pred_points - gt_points) ** 2, axis=1))
        last_distance = float(np.sqrt(np.sum((pred_points[-1] - gt_points[-1]) ** 2)))
        each_distance = float(np.mean(distance))

        mold_path = str(test_dataset.mold_line_paths[index])
        type_index = mold_path.find("type")
        type_id = mold_path[type_index : type_index + 6]
        sample_id = os.path.basename(mold_path)
        type_dir = os.path.join(result_root, type_id)
        os.makedirs(type_dir, exist_ok=True)
        np.savetxt(os.path.join(type_dir, sample_id), pred_points)

        rows.append(
            {
                "type": type_id,
                "id": sample_id,
                "last point": last_distance,
                "each sample": each_distance,
            }
        )
        mean_last += last_distance
        mean_each += each_distance
        max_last = max(max_last, last_distance)
        max_each = max(max_each, each_distance)
        min_last = min(min_last, last_distance)
        min_each = min(min_each, each_distance)
        logging.info("%s %s Distance of last point: %s", sample_id, type_id, last_distance)
        logging.info("%s %s Distance for each sample: %s", sample_id, type_id, each_distance)

    sample_count = max(len(rows), 1)
    mean_last /= sample_count
    mean_each /= sample_count
    pd.DataFrame(rows).to_csv(os.path.join(logs_save_path, "unloading.csv"), index=False)

    logging.info("Test Error for Stage: unloading")
    logging.info("mean distance of last point: %s", mean_last)
    logging.info("max distance of last point: %s", max_last)
    logging.info("min distance of last point: %s", min_last)
    logging.info("mean of distance for each sample: %s", mean_each)
    logging.info("max of distance for each sample: %s", max_each)
    logging.info("min of distance for each sample: %s", min_each)

    print(f"mean loss for pred unloaded strip: {mean_test_loss}")
    print(f"mean distance of last point: {mean_last}")
    print(f"mean of distance for each sample: {mean_each}")
    print(f"log={logs_save_path}")


def main():
    exp_name = make_run_name(mode, mode_id)
    device = torch.device(f"cuda:{device_id}" if torch.cuda.is_available() else "cpu")
    logs_save_path = configure_logging(logs_path, exp_name)

    low_root = resolve_data_root(low_data_path)
    high_root = resolve_data_root(high_data_path)

    low_ratios = {
        "start": start_dataset_ratio,
        "train": train_dataset_ratio,
        "eval": eval_dataset_ratio,
    }
    high_ratios = {
        "start": high_start_dataset_ratio,
        "train": high_train_dataset_ratio,
        "eval": high_eval_dataset_ratio,
    }

    if mode == "train":
        low_train_dataset = make_dataset(low_root, "train", low_ratios)
        low_eval_dataset = make_dataset(low_root, "eval", low_ratios)
        high_train_dataset = make_dataset(high_root, "train", high_ratios, is_high=True)
        high_eval_dataset = make_dataset(high_root, "eval", high_ratios, is_high=True)
        train(
            low_train_dataset,
            low_eval_dataset,
            high_train_dataset,
            high_eval_dataset,
            device,
            exp_name,
        )
    elif mode == "test":
        time_1 = time.time()
        test_dataset = make_dataset(high_root, "test", high_ratios, is_high=True)
        time_2 = time.time()
        test(high_root, test_dataset, device, exp_name, logs_save_path)
        time_3 = time.time()
        print(f"time1:{time_2 - time_1}")
        print(f"time2:{time_3 - time_1}")
    else:
        raise ValueError(f"Unsupported mode: {mode}")


if __name__ == "__main__":
    config = ConfigParser()
    config.read("./configs/config.ini", encoding="utf-8")

    mode = config.get("settings", "mode")
    mode_id = config.getint("settings", "mode_id")
    finetuning_id = config.getint("settings", "finetuning_id")
    device_id = config.getint("settings", "device_id")

    data_path = config.get("settings", "data_path")
    low_data_path = config.get("settings", "low_data_path")
    high_data_path = config.get("settings", "high_data_path")

    checkpoints_path = config.get("settings", "checkpoints_path")
    finetuning_checkpoints_path = config.get("settings", "finetuning_checkpoints_path")
    logs_path = config.get("settings", "logs_path")
    num_workers = config.getint("settings", "num_workers")

    require_additional_eval = config.getboolean("settings", "require_additional_eval")
    require_additional_eval_path = config.get("settings", "require_additional_eval_path")

    start_dataset_ratio = config.getfloat("settings", "start_dataset_ratio")
    train_dataset_ratio = config.getfloat("settings", "train_dataset_ratio")
    eval_dataset_ratio = config.getfloat("settings", "eval_dataset_ratio")

    high_start_dataset_ratio = config.getfloat("settings", "high_start_dataset_ratio")
    high_train_dataset_ratio = config.getfloat("settings", "high_train_dataset_ratio")
    high_eval_dataset_ratio = config.getfloat("settings", "high_eval_dataset_ratio")

    is_frozen_CL = config.getboolean("settings", "is_frozen_CL")
    is_frozen_CS = config.getboolean("settings", "is_frozen_CS")
    is_frozen_MP = config.getboolean("settings", "is_frozen_MP")
    is_frozen_OFF = config.getboolean("settings", "is_frozen_OFF")
    is_frozen_low_DP = config.getboolean("settings", "is_frozen_low_DP")

    is_require_finetuning = config.getboolean("settings", "is_require_finetuning")
    finetuning_epoch = config.getint("settings", "finetuning_epoch")

    epochs = config.getint("hyper_parameters", "epochs")
    seed = config.getint("hyper_parameters", "seed")

    train_batch_size = config.getint("hyper_parameters", "train_batch_size")
    eval_batch_size = config.getint("hyper_parameters", "eval_batch_size")
    test_batch_size = config.getint("hyper_parameters", "test_batch_size")

    lr_p = config.getfloat("hyper_parameters", "lr_p")
    lr_r = config.getfloat("hyper_parameters", "lr_r")
    weight_decay_p = config.getfloat("hyper_parameters", "weight_decay_p")
    weight_decay_r = config.getfloat("hyper_parameters", "weight_decay_r")
    lr_p_decay_min = config.getfloat("hyper_parameters", "lr_p_decay_min")
    lr_r_decay_min = config.getfloat("hyper_parameters", "lr_r_decay_min")

    high_train_batch_size = config.getint("hyper_parameters", "high_train_batch_size")
    high_eval_batch_size = config.getint("hyper_parameters", "high_eval_batch_size")
    high_test_batch_size = config.getint("hyper_parameters", "high_test_batch_size")
    high_lr_p = config.getfloat("hyper_parameters", "high_lr_p")
    high_weight_decay_p = config.getfloat("hyper_parameters", "high_weight_decay_p")
    high_lr_p_min = config.getfloat("hyper_parameters", "high_lr_p_min")

    warm_up_flag = config.getboolean("hyper_parameters", "warm_up_flag")
    warm_up_step_ratio = config.getfloat("hyper_parameters", "warm_up_step_ratio")
    warm_up_init_lr = config.getfloat("hyper_parameters", "warm_up_init_lr")
    warm_up_max_lr = config.getfloat("hyper_parameters", "warm_up_max_lr")

    main()
