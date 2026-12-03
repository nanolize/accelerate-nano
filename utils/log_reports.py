# Copyright 2022 The HuggingFace Team. All rights reserved.
# Licensed under the Apache License, Version 2.0; see the LICENSE file.
import json
import os
from datetime import date
from pathlib import Path

from tabulate import DataRow, TableFormat, tabulate


bars = DataRow("", "|", "|")
hf_table_format = TableFormat(
    lineabove=None,
    linebelowheader=None,
    linebetweenrows=None,
    linebelow=None,
    headerrow=bars,
    datarow=bars,
    padding=1,
    with_header_hide=None,
)


def table(rows, headers):
    return tabulate(rows, headers=headers, tablefmt=hf_table_format, stralign="right")


def plain(text):
    return {"type": "plain_text", "text": text, "emoji": True}


def section(text):
    return {"type": "section", "text": {"type": "mrkdwn", "text": text}}


test_type = os.environ.get("TEST_TYPE", "")
payload = [{"type": "header", "text": plain(f"🤗 Accelerate nightly {test_type} test results")}]

# One (log name, {test file: [[class, test], ...]}) pair per log that holds failed tests; the logs are consumed.
group_info = []
for log in Path().glob("*.log"):
    files2failed = {}
    with open(log) as f:
        for line in f:
            line = json.loads(line)
            if line.get("nodeid", "") != "" and line.get("duration") is not None and line.get("outcome") == "failed":
                file, *test = line["nodeid"].split("::")
                files2failed.setdefault(file.split("/")[-1], []).append(test)
    if files2failed:
        group_info.append((str(log), files2failed))
    log.unlink()

if group_info:
    message = ""
    for name, files2failed in group_info:
        num_failed = sum(map(len, files2failed.values()))
        message += f"*{name[1:]}: {num_failed} failed test{'' if num_failed == 1 else 's'}*\n"
        # set(list(...)) keeps the row order of a set built from every failed test's file.
        counts = [[file, len(files2failed[file])] for file in set(list(files2failed))]
        message += f"\n```\n{table(counts, ['Test Location', 'Num Failed'])}\n```"
    if len(message) > 3000:
        err = "Too many failed tests, please see the full report in the Action results."
        message = message[: 2990 - len(err)] + f"\n...\n```\n{err}"
    print(f"### {message}")
else:
    message = "No failed tests! 🤗"
    print(f"## {message}")
    payload.append({"type": "section", "text": plain(message)})

if test_type != "":
    from slack_sdk import WebClient

    client = WebClient(token=os.environ["SLACK_API_TOKEN"])
    if group_info:
        details = section("*For more details:*")
        details["accessory"] = {
            "type": "button",
            "text": plain("Check Action results"),
            "url": f"https://github.com/{os.environ['GITHUB_REPOSITORY']}/actions/runs/{os.environ['GITHUB_RUN_ID']}",
        }
        today = {"type": "plain_text", "text": f"Nightly {test_type} test results for {date.today()}"}
        payload += [section(message), details, {"type": "context", "elements": [today]}]
    ts = client.chat_postMessage(channel="#accelerate-ci-daily", text=message, blocks=payload).data["ts"]
    for _, files2failed in group_info:
        for test_location, test_failures in files2failed.items():
            # A class name is shown only on the first of its consecutive rows.
            test_class = ""
            for row in test_failures:
                if row[0] != test_class:
                    test_class = row[0]
                else:
                    row[0] = ""
            client.chat_postMessage(
                channel="#accelerate-ci-daily",
                thread_ts=ts,
                blocks=[section(f"Test location: {test_location}\n```\n{table(test_failures, ['Class', 'Test'])}\n```")],
            )
