"""Run the final evaluation of the selected flower classification model."""
import hydra
import mlflow
import tensorflow as tf
from omegaconf import DictConfig, OmegaConf

from flower_classifier.flower_data import load_datasets
from flower_classifier.flower_model import (
    build_model,
    evaluate_model,
    flatten_config,
    get_data_version,
    log_training_history,
    plot_confusion_matrix,
    plot_training_history,
    train_model,
)


@hydra.main(config_path="../../conf", config_name="config", version_base=None)
def main(cfg: DictConfig):
    """Train the selected model and evaluate it on the test dataset."""
    mlflow.set_tracking_uri(cfg.mlflow.tracking_uri)
    mlflow.set_experiment(cfg.mlflow.experiment_name)

    with mlflow.start_run(run_name="final_evaluation"):

        # Log the configuration used
        mlflow.log_params(flatten_config(OmegaConf.to_container(cfg, resolve=True)))
        mlflow.set_tag("data_version", get_data_version(cfg.data.processed_dir))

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
        mlflow.log_figure(plot_training_history(history), "plots/training_history.png")

        # evaluate on the test set
        results = evaluate_model(dnn_model, test_set, image_cat)

        # Log test metrics
        mlflow.log_metrics({
            "test_loss": float(results["test_loss"]),
            "test_accuracy": float(results["test_accuracy"]),
        })

        # Log confusion matrix
        mlflow.log_figure(
            plot_confusion_matrix(results["confusion_matrix"], image_cat),
            "plots/confusion_matrix.png",
        )

        # Log classification report
        mlflow.log_text(results["report"], "classification_report.txt")

        # Log model
        mlflow.keras.log_model(dnn_model, name="model")


if __name__ == "__main__":
    main()
