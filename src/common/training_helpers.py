"""Training helpers module for package"""

from lightning.pytorch.loggers import NeptuneLogger, TensorBoardLogger, MLFlowLogger


def get_training_logger(
        selected_logger: str,
        tracking_uri: str,
        experiment_name: str,
        neptune_token: str = "",
        neptune_project: str = "",
):
    """
    Function to wrap common behaviour for providing logger
    :param selected_logger: selected logger name
    :param tracking_uri: tracking uri for mlflow logger
    :param experiment_name: experiment name for mlflow logger
    :param neptune_token: neptune token for neptune logger
    :param neptune_project: neptune project name for neptune logger
    :return: pytorch lightning logger instance
    """
    logger = None
    if selected_logger == "mlflow":
        logger = MLFlowLogger(
            experiment_name=experiment_name,
            tracking_uri=tracking_uri,
            save_dir="../logs",
            artifact_location="./logs",
        )
    elif selected_logger == "neptune":
        logger = NeptuneLogger(
            project=neptune_project,
            api_token=neptune_token,
            save_dir="../logs",
        )
    elif selected_logger == "tensorboard":
        logger = TensorBoardLogger(save_dir="../logs")
    else:
        logger = MLFlowLogger(
            experiment_name=experiment_name,
            tracking_uri=tracking_uri,
            save_dir="../logs",
        )

    return logger
