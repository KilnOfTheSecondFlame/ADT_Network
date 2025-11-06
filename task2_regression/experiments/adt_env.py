"""experiment for the ADT Network."""

import os
import sys

# add base path to sys to get importable modules
sys.path.append(os.path.join(os.path.dirname(__file__), "..", ".."))
# set gpu private
os.environ["TF_GPU_THREAD_MODE"] = "gpu_private"

import argparse
import datetime
import glob
import json
import logging
from pathlib import Path
from uuid import uuid4

import tensorflow as tf

from task2_regression.models.adt_env import ADT, pearson_loss, pearson_metric
from utils.dataset_generator import DataGenerator, create_tf_dataset
from utils.tensorflow_utils import load_weights_by_name

script_parser = argparse.ArgumentParser(
    prog="ADTNetTraining",
    description="Trains or evaluates an ADTNetwork model. Use a checkpoint argument to"
    "do the evaluation, otherwise it is assumed you want to train a new"
    "model.",
    usage="python task2_regression/experiments/adt_env.py",
)
script_parser.add_argument(
    "-a",
    "--assets_path",
    default="assets/training",
    help="Path to save model and log files to",
)
script_parser.add_argument(
    "-c",
    "--checkpoint_path",
    default=None,
    help="If set the script will evaluate the model checkpoint under the provided path "
    "of the ADTNetwork model on the DTU dataset.",
)
script_arguments = script_parser.parse_args()


def evaluate_model(model, test_dict):
    """Evaluate a model.

    Parameters
    ----------
    model: tf.keras.Model
        Model to evaluate.
    test_dict: dict
        Mapping between a subject and a tf.data.Dataset containing the test
        set for the subject.

    Returns
    -------
    dict
        Mapping between a subject and the loss/evaluation score on the test set
    """
    evaluation = {}
    for subject, ds_test in test_dict.items():
        logging.info(f"Scores for subject {subject}:")
        results = model.evaluate(ds_test, verbose=2)

        metrics = model.metrics_names
        evaluation[subject] = dict(zip(metrics, results))

    return evaluation


if __name__ == "__main__":
    date_string = datetime.datetime.now().strftime("%Y%m%dT%H%M%S")
    model_uuid = uuid4()
    assets_path = Path(script_arguments.assets_path)

    # Parameters
    # Length of the decision window
    fs = 64
    window_length = 5 * fs  # 5 seconds
    # Hop length between two consecutive decision windows
    hop_length = 1 * fs
    epochs = 100
    patience = 10
    batch_size = 64
    only_evaluate = False
    training_log_filename = f"{date_string}_{model_uuid}_training_log.csv"
    results_filename = f"{date_string}_{model_uuid}_eval.json"

    utils_folder = Path(__file__).parent.parent.parent / "utils"
    config_path = utils_folder / "config.json"

    # Load the config
    with open(config_path) as fp:
        config = json.load(fp)

    # Provide the path of the dataset
    # which is split already to train, val, test

    data_folder = (
        Path(config["dataset_folder"])
        / config["derivatives_folder"]
        / config["split_folder"]
    )
    stimulus_features = ["envelope"]
    features = ["eeg"] + stimulus_features

    # Create a directory to store (intermediate) results
    results_folder = assets_path / f"{date_string}_{model_uuid}_results_adt"
    results_folder.mkdir(parents=True, exist_ok=True)

    checkpoint_path = None
    if script_arguments.checkpoint_path is not None:
        only_evaluate = True
        checkpoint_path = Path(script_arguments.checkpoint_path)

    # create the model
    model = ADT(
        chans=64,
        outputDims=1,
        F=8,
        T=16,
        D=4,
        heads=4,
        ff_dim=128,
        blocks=4,
        mask=True,
        use_bias=False,
        lrate=0.5,
    )
    model.compile(
        tf.keras.optimizers.Adam(learning_rate=0.001),
        loss=pearson_loss,
        metrics=[pearson_metric],
    )
    model_path = results_folder / "model.keras"  # HDF5 considered legacy for model save

    if only_evaluate:
        model.build(input_shape=(None, 320, 64))
        try:
            model.load_weights(checkpoint_path)
        except ValueError:
            print("`model.load` encountered an error, using fallback method")
            load_weights_by_name(model, checkpoint_path)
    else:
        train_files = [
            x
            for x in glob.glob(os.path.join(data_folder, "train_-_*"))
            if os.path.basename(x).split("_-_")[-1].split(".")[0] in features
        ]
        # Create list of numpy array files
        train_generator = DataGenerator(train_files, window_length)
        dataset_train = create_tf_dataset(
            train_generator,
            window_length,
            None,
            hop_length,
            batch_size,
            data_types=(tf.float32, tf.float32),
            feature_dims=(64, 1),
        )

        # Create the generator for the validation set
        val_files = [
            x
            for x in glob.glob(os.path.join(data_folder, "val_-_*"))
            if os.path.basename(x).split("_-_")[-1].split(".")[0] in features
        ]
        val_generator = DataGenerator(val_files, window_length)
        dataset_val = create_tf_dataset(
            val_generator,
            window_length,
            None,
            hop_length,
            batch_size,
            data_types=(tf.float32, tf.float32),
            feature_dims=(64, 1),
        )

        # Train the model
        model.fit(
            dataset_train,
            epochs=epochs,
            validation_data=dataset_val,
            callbacks=[
                tf.keras.callbacks.ModelCheckpoint(model_path, save_best_only=True),
                tf.keras.callbacks.CSVLogger(results_folder / training_log_filename),
                tf.keras.callbacks.EarlyStopping(
                    patience=patience, restore_best_weights=True
                ),
                tf.keras.callbacks.ReduceLROnPlateau(
                    monitor="val_loss",
                    factor=0.5,
                    patience=5,
                    mode="auto",
                    min_lr=0.0001,
                ),
            ],
        )

    # Evaluate the model on test set
    # Create a dataset generator for each test subject
    test_files = [
        x
        for x in glob.glob(os.path.join(data_folder, "test_-_*"))
        if os.path.basename(x).split("_-_")[-1].split(".")[0] in features
    ]
    # Get all different subjects from the test set
    subjects = list(set([os.path.basename(x).split("_-_")[1] for x in test_files]))
    datasets_test = {}
    # Create a generator for each subject
    for sub in subjects:
        files_test_sub = [f for f in test_files if sub in os.path.basename(f)]
        test_generator = DataGenerator(files_test_sub, window_length)
        datasets_test[sub] = create_tf_dataset(
            test_generator,
            window_length,
            None,
            hop_length,
            batch_size=64,
            data_types=(tf.float32, tf.float32),
            feature_dims=(64, 1),
        )

    evaluation = evaluate_model(model, datasets_test)

    # We can save our results in a json encoded file
    results_path = results_folder / results_filename
    with open(results_path, "w") as fp:
        json.dump(evaluation, fp)
    logging.info(f"Results saved at {results_path}")
