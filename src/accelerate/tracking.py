# Copyright 2022 The HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import importlib
import json
import os
import time
import warnings
from functools import wraps
from typing import Any, Optional, Union

import yaml
from packaging import version

from .logging import get_logger
from .state import PartialState
from .utils import (
    LoggerType,
    compare_versions,
    is_aim_available,
    is_clearml_available,
    is_comet_ml_available,
    is_dvclive_available,
    is_mlflow_available,
    is_swanlab_available,
    is_tensorboard_available,
    is_trackio_available,
    is_wandb_available,
    listify,
    str_to_bool,
)


_available_trackers = [
    logger_type
    for is_available, logger_type in (
        (is_tensorboard_available, LoggerType.TENSORBOARD),
        (is_wandb_available, LoggerType.WANDB),
        (is_comet_ml_available, LoggerType.COMETML),
        (is_aim_available, LoggerType.AIM),
        (is_mlflow_available, LoggerType.MLFLOW),
        (is_clearml_available, LoggerType.CLEARML),
        (is_dvclive_available, LoggerType.DVCLIVE),
        (is_swanlab_available, LoggerType.SWANLAB),
        (is_trackio_available, LoggerType.TRACKIO),
    )
    if is_available()
]

logger = get_logger(__name__)


def on_main_process(function):
    """Runs a tracker method on the main process only, unless the tracker sets `main_process_only` to False."""

    @wraps(function)
    def execute_on_main_process(self, *args, **kwargs):
        if getattr(self, "main_process_only", False):
            return PartialState().on_main_process(function)(self, *args, **kwargs)
        return function(self, *args, **kwargs)

    return execute_on_main_process


def get_available_trackers():
    return _available_trackers


def _debug_initialized(description):
    logger.debug(f"Initialized {description}")
    logger.debug(
        "Make sure to log any initial configurations with `self.store_init_configuration` before training!"
    )


class GeneralTracker:
    """Base of the trackers. A subclass defines `name`, `requires_logging_directory` and a `tracker` property,
    and `main_process_only = False` when it handles the processes itself."""

    main_process_only = True

    def __init__(self, _blank=False):
        if _blank:
            return
        missing = [f"`{attr}`" for attr in ("name", "requires_logging_directory") if not hasattr(self, attr)]
        if "tracker" not in dir(self):
            missing.append("`tracker`")
        if missing:
            raise NotImplementedError(
                "The implementation for this tracker class is missing the following "
                f"required attributes. Please define them in the class definition: {', '.join(missing)}"
            )

    def start(self):
        pass

    def store_init_configuration(self, values: dict):
        pass

    def log(self, values: dict, step: Optional[int] = None, **kwargs):
        pass

    def finish(self):
        pass


class TensorBoardTracker(GeneralTracker):
    name = "tensorboard"
    requires_logging_directory = True

    def __init__(self, run_name: str, logging_dir: Union[str, os.PathLike], **kwargs):
        super().__init__()
        self.run_name = run_name
        self.logging_dir_param = logging_dir
        self.init_kwargs = kwargs

    @on_main_process
    def start(self):
        try:
            from torch.utils import tensorboard
        except ModuleNotFoundError:
            import tensorboardX as tensorboard
        self.logging_dir = os.path.join(self.logging_dir_param, self.run_name)
        self.writer = tensorboard.SummaryWriter(self.logging_dir, **self.init_kwargs)
        _debug_initialized(f"TensorBoard project {self.run_name} logging to {self.logging_dir}")

    @property
    def tracker(self):
        return self.writer

    @on_main_process
    def store_init_configuration(self, values: dict):
        self.writer.add_hparams(values, metric_dict={})
        self.writer.flush()
        dir_name = os.path.join(self.logging_dir, str(time.time()))
        os.makedirs(dir_name, exist_ok=True)
        with open(os.path.join(dir_name, "hparams.yml"), "w") as outfile:
            try:
                yaml.dump(values, outfile)
            except yaml.representer.RepresenterError:
                logger.error("Serialization to store hyperparameters failed")
                raise
        logger.debug("Stored initial configuration hyperparameters to TensorBoard and hparams yaml file")

    @on_main_process
    def log(self, values: dict, step: Optional[int] = None, **kwargs):
        for k, v in listify(values).items():
            if isinstance(v, (int, float)):
                self.writer.add_scalar(k, v, global_step=step, **kwargs)
            elif isinstance(v, str):
                self.writer.add_text(k, v, global_step=step, **kwargs)
            elif isinstance(v, dict):
                self.writer.add_scalars(k, v, global_step=step, **kwargs)
        self.writer.flush()
        logger.debug("Successfully logged to TensorBoard")

    @on_main_process
    def log_images(self, values: dict, step: Optional[int] = None, **kwargs):
        for k, v in values.items():
            self.writer.add_images(k, v, global_step=step, **kwargs)
        logger.debug("Successfully logged images to TensorBoard")

    @on_main_process
    def finish(self):
        self.writer.close()
        logger.debug("TensorBoard writer closed")


# WandB, trackio and SwanLab share one API. These methods (the first one also serves CometML) are for a tracker
# class with the module name of its library as `_library` and `_label` for the messages; the library is imported
# late, on use.


def _run_init(self, run_name: str, **kwargs):
    GeneralTracker.__init__(self)
    self.run_name = run_name
    self.init_kwargs = kwargs


@on_main_process
def _run_start(self):
    library = importlib.import_module(self._library)
    self.run = library.init(project=self.run_name, **self.init_kwargs)
    if self._library == "swanlab":
        library.config["FRAMEWORK"] = "🤗Accelerate"
    _debug_initialized(f"{self._label} project {self.run_name}")


@on_main_process
def _run_store_init_configuration(self, values: dict):
    importlib.import_module(self._library).config.update(values, allow_val_change=True)
    logger.debug(f"Stored initial configuration hyperparameters to {self._label}")


@on_main_process
def _run_log(self, values: dict, step: Optional[int] = None, **kwargs):
    self.run.log(values, step=step, **kwargs)
    logger.debug(f"Successfully logged to {self._label}")


@on_main_process
def _run_log_images(self, values: dict, step: Optional[int] = None, **kwargs):
    image_class = importlib.import_module(self._library).Image
    for k, v in values.items():
        self.log({k: [image_class(image) for image in v]}, step=step, **kwargs)
    logger.debug(f"Successfully logged images to {self._label}")


@on_main_process
def _run_finish(self):
    self.run.finish()
    logger.debug(f"{self._label} run closed")


class WandBTracker(GeneralTracker):
    name = _library = "wandb"
    _label = "WandB"
    requires_logging_directory = False
    main_process_only = False

    __init__ = _run_init
    start = _run_start
    tracker = property(lambda self: self.run)
    store_init_configuration = _run_store_init_configuration
    log = _run_log
    log_images = _run_log_images
    finish = _run_finish

    @on_main_process
    def log_table(
        self,
        table_name: str,
        columns: Optional[list[str]] = None,
        data: Optional[list[list[Any]]] = None,
        dataframe: Any = None,
        step: Optional[int] = None,
        **kwargs,
    ):
        import wandb

        values = {table_name: wandb.Table(columns=columns, data=data, dataframe=dataframe)}
        self.log(values, step=step, **kwargs)


class TrackioTracker(GeneralTracker):
    name = _library = _label = "trackio"
    requires_logging_directory = False
    main_process_only = False

    __init__ = _run_init
    start = _run_start
    tracker = property(lambda self: self.run)
    store_init_configuration = _run_store_init_configuration
    log = _run_log
    finish = _run_finish


class CometMLTracker(GeneralTracker):
    name = "comet_ml"
    requires_logging_directory = False

    __init__ = _run_init

    @on_main_process
    def start(self):
        import comet_ml

        if compare_versions(version.parse(comet_ml.__version__), ">=", "3.41.0"):
            self.writer = comet_ml.start(project_name=self.run_name, **self.init_kwargs)
        else:
            logger.info("Update `comet_ml` (>=3.41.0) for experiment reuse and offline support.")
            self.writer = comet_ml.Experiment(project_name=self.run_name, **self.init_kwargs)
        _debug_initialized(f"CometML project {self.run_name}")

    @property
    def tracker(self):
        return self.writer

    @on_main_process
    def store_init_configuration(self, values: dict):
        self.writer.log_parameters(values)
        logger.debug("Stored initial configuration hyperparameters to Comet")

    @on_main_process
    def log(self, values: dict, step: Optional[int] = None, **kwargs):
        if step is not None:
            self.writer.set_step(step)
        for k, v in values.items():
            if isinstance(v, (int, float)):
                self.writer.log_metric(k, v, step=step, **kwargs)
            elif isinstance(v, str):
                self.writer.log_other(k, v, **kwargs)
            elif isinstance(v, dict):
                self.writer.log_metrics(v, step=step, **kwargs)
        logger.debug("Successfully logged to Comet")

    @on_main_process
    def finish(self):
        self.writer.end()
        logger.debug("Comet run flushed")


class AimTracker(GeneralTracker):
    name = "aim"
    requires_logging_directory = True

    def __init__(self, run_name: str, logging_dir: Optional[Union[str, os.PathLike]] = ".", **kwargs):
        super().__init__()
        self.run_name = run_name
        self.aim_repo_path = logging_dir
        self.init_kwargs = kwargs

    @on_main_process
    def start(self):
        from aim import Run

        self.writer = Run(repo=self.aim_repo_path, **self.init_kwargs)
        self.writer.name = self.run_name
        _debug_initialized(f"Aim project {self.run_name}")

    @property
    def tracker(self):
        return self.writer

    @on_main_process
    def store_init_configuration(self, values: dict):
        self.writer["hparams"] = values

    @on_main_process
    def log(self, values: dict, step: Optional[int] = None, **kwargs):
        for key, value in values.items():
            self.writer.track(value, name=key, step=step, **kwargs)

    @on_main_process
    def log_images(self, values: dict, step: Optional[int] = None, kwargs: Optional[dict[str, dict]] = None):
        """`values` maps a name to an image or an (image, caption) tuple; `kwargs` may hold the keyword arguments
        of `aim.Image` under "aim_image" and those of `Run.track` under "track"."""
        import aim

        kwargs = kwargs or {}
        for key, value in values.items():
            img, caption = value if isinstance(value, tuple) else (value, "")
            aim_image = aim.Image(img, caption=caption, **kwargs.get("aim_image", {}))
            self.writer.track(aim_image, name=key, step=step, **kwargs.get("track", {}))

    @on_main_process
    def finish(self):
        self.writer.close()


class MLflowTracker(GeneralTracker):
    """The environment variables MLFLOW_EXPERIMENT_NAME, MLFLOW_RUN_ID, MLFLOW_TAGS (JSON) and MLFLOW_NESTED_RUN
    override the arguments of the same names."""

    name = "mlflow"
    requires_logging_directory = False

    def __init__(
        self,
        experiment_name: Optional[str] = None,
        logging_dir: Optional[Union[str, os.PathLike]] = None,
        run_id: Optional[str] = None,
        tags: Optional[Union[dict[str, Any], str]] = None,
        nested_run: Optional[bool] = False,
        run_name: Optional[str] = None,
        description: Optional[str] = None,
    ):
        tags = os.environ.get("MLFLOW_TAGS", tags)
        if isinstance(tags, str):
            tags = json.loads(tags)

        nested_run = os.environ.get("MLFLOW_NESTED_RUN", nested_run)
        if isinstance(nested_run, str):
            nested_run = str_to_bool(nested_run) == 1

        self.experiment_name = os.environ.get("MLFLOW_EXPERIMENT_NAME", experiment_name)
        self.logging_dir = logging_dir
        self.run_id = os.environ.get("MLFLOW_RUN_ID", run_id)
        self.tags = tags
        self.nested_run = nested_run
        self.run_name = run_name
        self.description = description

    @on_main_process
    def start(self):
        import mlflow

        exps = mlflow.search_experiments(filter_string=f"name = '{self.experiment_name}'")
        if len(exps) > 0:
            if len(exps) > 1:
                logger.warning("Multiple experiments with the same name found. Using first one.")
            experiment_id = exps[0].experiment_id
        else:
            experiment_id = mlflow.create_experiment(
                name=self.experiment_name,
                artifact_location=self.logging_dir,
                tags=self.tags,
            )

        self.active_run = mlflow.start_run(
            run_id=self.run_id,
            experiment_id=experiment_id,
            run_name=self.run_name,
            nested=self.nested_run,
            tags=self.tags,
            description=self.description,
        )
        _debug_initialized(f"mlflow experiment {self.experiment_name}")

    @property
    def tracker(self):
        return self.active_run

    @on_main_process
    def store_init_configuration(self, values: dict):
        import mlflow

        limits = mlflow.utils.validation
        values_list = []
        for name, value in values.items():
            if len(str(value)) > limits.MAX_PARAM_VAL_LENGTH:
                logger.warning_once(
                    f'Accelerate is attempting to log a value of "{value}" for key "{name}" as a parameter. MLflow\'s'
                    f" log_param() only accepts values no longer than {limits.MAX_PARAM_VAL_LENGTH} characters so we dropped this attribute."
                )
            else:
                values_list.append((name, value))

        # MLflow limits the number of parameters of one request
        for i in range(0, len(values_list), limits.MAX_PARAMS_TAGS_PER_BATCH):
            mlflow.log_params(dict(values_list[i : i + limits.MAX_PARAMS_TAGS_PER_BATCH]))

        logger.debug("Stored initial configuration hyperparameters to MLflow")

    @on_main_process
    def log(self, values: dict, step: Optional[int] = None, **kwargs):
        metrics = {}
        for k, v in values.items():
            if isinstance(v, (int, float)):
                metrics[k] = v
            else:
                logger.warning_once(
                    f'MLflowTracker is attempting to log a value of "{v}" of type {type(v)} for key "{k}" as a metric. '
                    "MLflow's log_metric() only accepts float and int types so we dropped this attribute."
                )
        import mlflow

        mlflow.log_metrics(metrics, step=step, **kwargs)
        logger.debug("Successfully logged to mlflow")

    @on_main_process
    def log_figure(self, figure: Any, artifact_file: str, **save_kwargs):
        import mlflow

        mlflow.log_figure(figure=figure, artifact_file=artifact_file, **save_kwargs)
        logger.debug("Successfully logged image to mlflow")

    @on_main_process
    def log_artifacts(self, local_dir: str, artifact_path: Optional[str] = None):
        import mlflow

        mlflow.log_artifacts(local_dir=local_dir, artifact_path=artifact_path)
        logger.debug("Successfully logged artofact to mlflow")

    @on_main_process
    def log_artifact(self, local_path: str, artifact_path: Optional[str] = None):
        import mlflow

        mlflow.log_artifact(local_path=local_path, artifact_path=artifact_path)
        logger.debug("Successfully logged artofact to mlflow")

    @on_main_process
    def finish(self):
        import mlflow

        mlflow.end_run()


class ClearMLTracker(GeneralTracker):
    """Uses the current ClearML task when there is one, and then leaves it open on `finish`."""

    name = "clearml"
    requires_logging_directory = False

    def __init__(self, run_name: Optional[str] = None, **kwargs):
        super().__init__()
        self.user_provided_run_name = run_name
        self._initialized_externally = False
        self.init_kwargs = kwargs

    @on_main_process
    def start(self):
        from clearml import Task

        current_task = Task.current_task()
        if current_task:
            self._initialized_externally = True
            self.task = current_task
            return

        task_init_args = {**self.init_kwargs}
        task_init_args.setdefault("project_name", os.environ.get("CLEARML_PROJECT", self.user_provided_run_name))
        task_init_args.setdefault("task_name", os.environ.get("CLEARML_TASK", self.user_provided_run_name))
        self.task = Task.init(**task_init_args)

    @property
    def tracker(self):
        return self.task

    @on_main_process
    def store_init_configuration(self, values: dict):
        return self.task.connect_configuration(values)

    @on_main_process
    def log(self, values: dict[str, Union[int, float]], step: Optional[int] = None, **kwargs):
        clearml_logger = self.task.get_logger()
        for k, v in values.items():
            if not isinstance(v, (int, float)):
                logger.warning_once(
                    "Accelerator is attempting to log a value of "
                    f'"{v}" of type {type(v)} for key "{k}" as a scalar. '
                    "This invocation of ClearML logger's  report_scalar() "
                    "is incorrect so we dropped this attribute."
                )
            elif step is None:
                clearml_logger.report_single_value(name=k, value=v, **kwargs)
            else:
                title, series = ClearMLTracker._get_title_series(k)
                clearml_logger.report_scalar(title=title, series=series, value=v, iteration=step, **kwargs)

    @on_main_process
    def log_images(self, values: dict, step: Optional[int] = None, **kwargs):
        clearml_logger = self.task.get_logger()
        for k, v in values.items():
            title, series = ClearMLTracker._get_title_series(k)
            clearml_logger.report_image(title=title, series=series, iteration=step, image=v, **kwargs)

    @on_main_process
    def log_table(
        self,
        table_name: str,
        columns: Optional[list[str]] = None,
        data: Optional[list[list[Any]]] = None,
        dataframe: Any = None,
        step: Optional[int] = None,
        **kwargs,
    ):
        to_report = dataframe
        if dataframe is None:
            if data is None:
                raise ValueError(
                    "`ClearMLTracker.log_table` requires that `data` to be supplied if `dataframe` is `None`"
                )
            to_report = [columns] + data if columns else data
        title, series = ClearMLTracker._get_title_series(table_name)
        self.task.get_logger().report_table(title=title, series=series, table_plot=to_report, iteration=step, **kwargs)

    @on_main_process
    def finish(self):
        if self.task and not self._initialized_externally:
            self.task.close()

    @staticmethod
    def _get_title_series(name):
        """Splits "eval_x", "test_x" or "train_x" into ("x", prefix); other names are of the series "train"."""
        for prefix in ["eval", "test", "train"]:
            if name.startswith(prefix + "_"):
                return name[len(prefix) + 1 :], prefix
        return name, "train"


class DVCLiveTracker(GeneralTracker):
    name = "dvclive"
    requires_logging_directory = False

    def __init__(self, run_name: Optional[str] = None, live: Optional[Any] = None, **kwargs):
        super().__init__()
        self.live = live
        self.init_kwargs = kwargs

    @on_main_process
    def start(self):
        from dvclive import Live

        self.live = self.live if self.live is not None else Live(**self.init_kwargs)

    @property
    def tracker(self):
        return self.live

    @on_main_process
    def store_init_configuration(self, values: dict):
        self.live.log_params(values)

    @on_main_process
    def log(self, values: dict, step: Optional[int] = None, **kwargs):
        from dvclive.plots import Metric

        if step is not None:
            self.live.step = step
        for k, v in values.items():
            if Metric.could_log(v):
                self.live.log_metric(k, v, **kwargs)
            else:
                logger.warning_once(
                    "Accelerator attempted to log a value of "
                    f'"{v}" of type {type(v)} for key "{k}" as a scalar. '
                    "This invocation of DVCLive's Live.log_metric() "
                    "is incorrect so we dropped this attribute."
                )
        self.live.next_step()

    @on_main_process
    def finish(self):
        self.live.end()


class SwanLabTracker(GeneralTracker):
    name = _library = "swanlab"
    _label = "SwanLab"
    requires_logging_directory = False
    main_process_only = False

    __init__ = _run_init
    start = _run_start
    tracker = property(lambda self: self.run)
    store_init_configuration = _run_store_init_configuration
    log = _run_log
    log_images = _run_log_images
    finish = _run_finish


LOGGER_TYPE_TO_CLASS = {
    tracker_class.name: tracker_class
    for tracker_class in (
        AimTracker,
        CometMLTracker,
        MLflowTracker,
        TensorBoardTracker,
        WandBTracker,
        ClearMLTracker,
        DVCLiveTracker,
        SwanLabTracker,
        TrackioTracker,
    )
}


def register_tracker_class(tracker_class: type[GeneralTracker]):
    """Makes a custom tracker class available to `log_with` under its `name`."""
    if not (isinstance(tracker_class, type) and issubclass(tracker_class, GeneralTracker)):
        raise ValueError(f"`tracker_class` must be a subclass of `GeneralTracker`, but got {tracker_class}.")
    if not getattr(tracker_class, "name", None):
        raise ValueError("The tracker class to register must define a non-empty `name` attribute.")
    if not hasattr(tracker_class, "requires_logging_directory"):
        raise ValueError(
            "The tracker class to register must define a `requires_logging_directory` class attribute. "
            "Set it to `True` if the tracker needs a logging directory, or `False` otherwise."
        )
    if tracker_class.name in LOGGER_TYPE_TO_CLASS:
        warnings.warn(
            f"A tracker with the name '{tracker_class.name}' is already registered and will be overwritten by "
            f"{tracker_class}. This is especially significant when shadowing a built-in tracker."
        )
    LOGGER_TYPE_TO_CLASS[tracker_class.name] = tracker_class


def filter_trackers(
    log_with: list[Union[str, LoggerType, GeneralTracker]],
    logging_dir: Optional[Union[str, os.PathLike]] = None,
):
    """The trackers of `log_with` that can be used: tracker instances as they are, the others by name, without
    duplicates and without the built-in ones whose library is not installed ("all": every installed one)."""
    if log_with is None:
        return []
    if not isinstance(log_with, (list, tuple)):
        log_with = [log_with]
    if "all" in log_with or LoggerType.ALL in log_with:
        return [o for o in log_with if isinstance(o, GeneralTracker)] + get_available_trackers()
    loggers = []
    for log_type in log_with:
        if isinstance(log_type, GeneralTracker):
            loggers.append(log_type)
            continue
        is_builtin = log_type in LoggerType
        if is_builtin:
            log_type = LoggerType(log_type)
        elif str(log_type) not in LOGGER_TYPE_TO_CLASS:
            raise ValueError(f"Unsupported logging capability: {log_type}. Choose between {LoggerType.list()}")
        if log_type in loggers:
            continue
        if is_builtin and log_type not in get_available_trackers():
            logger.debug(f"Tried adding logger {log_type}, but package is unavailable in the system.")
        elif LOGGER_TYPE_TO_CLASS[str(log_type)].requires_logging_directory and logging_dir is None:
            raise ValueError(f"Logging with `{log_type}` requires a `logging_dir` to be passed in.")
        else:
            loggers.append(log_type)
    return loggers
