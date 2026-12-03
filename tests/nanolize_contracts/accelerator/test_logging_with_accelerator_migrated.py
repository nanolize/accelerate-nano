# Stands for tests/test_logging.py::test_log_stack, ::test_custom_stacklevel and
# ::test_verbosity_filters_logs: the tests as they stand there, with the state reset of their
# fixture done through the public accelerate.test_utils.testing.AccelerateTestCase.
import inspect
import logging
import os

import pytest

from accelerate import Accelerator
from accelerate import logging as accelerate_logging
from accelerate.logging import get_logger
from accelerate.test_utils.testing import AccelerateTestCase


def current_lineno() -> int:
    # A simple helper that returns the lineno of its call-site.
    caller_frame = inspect.currentframe().f_back
    caller_info = inspect.getframeinfo(caller_frame)
    return caller_info.lineno


class CustomLogger(logging.LoggerAdapter):
    # Mocks a user-defined custom logger wrapper that sets `stacklevel=3`.
    def log(self, level, msg, *args, **kwargs):
        # E.g. the user wants to modify `stacklevel`, `accelerate.logging`
        # should respect the user's `stacklevel`. For the specific value
        # of `3`, calling `CustomLogger.log()`, etc., should log that callsite,
        # rather than the callsite of the following `self.logger.log()`.
        kwargs["stacklevel"] = 3
        self.logger.log(level, msg, *args, **kwargs)


@pytest.fixture(scope="module")
def accelerator():
    accelerator = Accelerator()
    yield accelerator
    # The public test case resets the accelerator state when it is torn down.
    AccelerateTestCase().tearDown()


@pytest.mark.usefixtures("accelerator")
def test_log_stack(caplog):
    logger = get_logger(__name__)
    logging.basicConfig(
        format="%(filename)s:%(name)s:%(lineno)s:%(funcName)s - %(message)s",
        datefmt="%m/%d %H:%M:%S",
    )

    message = "Test"
    expected_message, _ = logger.process(message, {})
    lineno = current_lineno() + 1  # the next line is the actual callsite
    logger.warning(message)

    assert len(caplog.records) == 1
    rec = caplog.records[0]
    assert rec.levelname == logging.getLevelName(logging.WARNING)
    assert rec.filename == os.path.basename(__file__)
    assert rec.name == __name__
    assert rec.lineno == lineno
    assert rec.funcName == test_log_stack.__name__
    assert rec.message == expected_message


@pytest.mark.usefixtures("accelerator")
def test_custom_stacklevel(caplog):
    wrapped_logger = get_logger(__name__)
    logging.basicConfig(
        format="%(filename)s:%(name)s:%(lineno)s:%(funcName)s - %(message)s",
        datefmt="%m/%d %H:%M:%S",
    )
    logger = CustomLogger(wrapped_logger, {})

    message = "Test"
    expected_message, _ = wrapped_logger.process(message, {})
    lineno = current_lineno() + 1  # the next line is the actual callsite
    logger.warning(message)

    # `CustomLogger.log` set custom `stacklevel=3`, so `logger.warning` should
    # log its callsite (rather than those of the `warpped_logger`).
    assert len(caplog.records) == 1
    rec = caplog.records[0]
    assert rec.levelname == logging.getLevelName(logging.WARNING)
    assert rec.filename == os.path.basename(__file__)
    assert rec.name == __name__
    assert rec.lineno == lineno
    assert rec.funcName == test_custom_stacklevel.__name__
    assert rec.message == expected_message


@pytest.mark.usefixtures("accelerator")
def test_verbosity_filters_logs(caplog, monkeypatch):
    monkeypatch.delenv("ACCELERATE_LOG_LEVEL", raising=False)
    logger = get_logger("accelerate.test_verbosity")
    root_level = logging.getLogger().level
    with caplog.at_level(logging.WARNING, logger="accelerate"):
        accelerate_logging.set_verbosity_error()
        logger.warning("hidden warning")
        assert not caplog.records

        accelerate_logging.set_verbosity_warning()
        logger.warning("visible warning")
        assert len(caplog.records) == 1
        assert caplog.records[0].name == logger.name
        assert logging.getLogger().level == root_level
