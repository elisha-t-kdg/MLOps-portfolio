import hydra
import mlflow
import tensorflow as tf

from omegaconf import DictConfig

from flower_classifier.flower_data import load_datasets
from flower_classifier.flower_model import (
    build_model,
    train_model,
    evaluate_model,
    flatten_config,
    log_training_history,
    plot_training_history,
)


@hydra.main(config_path="../../conf", config_name="config", version_base=None)
def main(cfg: DictConfig):
    mlflow.set_tracking_uri(cfg.mlflow.tracking_uri)
    mlflow.set_experiment(cfg.mlflow.experiment_name)

    with mlflow.start_run(run_name="final_evaluation"):

        # Log the configuration used
        mlflow.log_params(flatten_config(cfg))

        # Set random seed
        tf.keras.utils.set_random_seed(cfg.seed)

        # Load all datasets
        train_set, validation_set, test_set, image_cat = load_datasets(
            cfg.data, cfg.seed
        )

        # build and train selected model
        dnn_model = build_model(cfg.model)

        history = train_model(
            dnn_model,
            train_set,
            validation_set,
            epochs=cfg.model.epochs,
            patience=cfg.model.early_stopping.patience,
            monitor=cfg.model.early_stopping.monitor,
        )

        log_training_history(history)
        plot_training_history(history)

        # evaluate on the test set
        evaluate_model(dnn_model, test_set, image_cat)

        # log model
        mlflow.keras.log_model(dnn_model, name="model")


if __name__ == "__main__":
    main()