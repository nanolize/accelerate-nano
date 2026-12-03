# Copyright 2024 The HuggingFace Team. All rights reserved.
# Licensed under the Apache License, Version 2.0; see the LICENSE file of the repository.

import argparse


class _StoreAction(argparse.Action):
    # Accepts `--some-option` as well as `--some_option` and records in `namespace.nondefault` the
    # destinations that were given on the command line.
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        option_strings = []
        for option_string in self.option_strings:
            option_strings.append(option_string)
            if "_" in option_string[2:]:
                option_strings.append(option_string.replace("_", "-"))
        self.option_strings = option_strings

    def __call__(self, parser, namespace, values, option_string=None):
        setattr(namespace, self.dest, values)
        if not hasattr(namespace, "nondefault"):
            namespace.nondefault = set()
        namespace.nondefault.add(self.dest)


class _StoreConstAction(_StoreAction):
    def __init__(self, option_strings, dest, const, default=None, required=False, help=None):
        super().__init__(
            option_strings=option_strings,
            dest=dest,
            nargs=0,
            const=const,
            default=default,
            required=required,
            help=help,
        )

    def __call__(self, parser, namespace, values, option_string=None):
        super().__call__(parser, namespace, self.const, option_string)


class _StoreTrueAction(_StoreConstAction):
    def __init__(self, option_strings, dest, default=None, required=False, help=None):
        super().__init__(option_strings, dest, True, default, required, help)


class CustomArgumentGroup(argparse._ArgumentGroup):
    def _add_action(self, action):
        # Replaces the stock store actions that argparse built by the ones above.
        args = vars(action)
        common = (args["option_strings"], args["dest"])
        rest = (args["default"], args["required"], args["help"])
        if isinstance(action, argparse._StoreTrueAction):
            action = _StoreTrueAction(*common, *rest)
        elif isinstance(action, argparse._StoreConstAction):
            action = _StoreConstAction(*common, args["const"], *rest)
        elif isinstance(action, argparse._StoreAction):
            action = _StoreAction(**args)
        return super()._add_action(action)


class CustomArgumentParser(argparse.ArgumentParser):
    def add_argument(self, *args, **kwargs):
        if "action" not in kwargs:
            kwargs["action"] = _StoreAction
        elif kwargs["action"] == "store_true":
            kwargs["action"] = _StoreTrueAction
        super().add_argument(*args, **kwargs)

    def add_argument_group(self, *args, **kwargs):
        group = CustomArgumentGroup(self, *args, **kwargs)
        self._action_groups.append(group)
        return group
