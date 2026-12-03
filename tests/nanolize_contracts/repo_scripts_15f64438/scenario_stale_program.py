# Copyright 2025 The HuggingFace Team. All rights reserved.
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
"""
Scenarios of the program utils/stale.py, run the way a user runs it (as __main__).

The program talks to GitHub through the third-party PyGithub client (`from github import Github`), which needs
the network. The scenarios therefore put an in-memory GitHub in the place of that client for the time of one run: a
repository with a few issues, which records what the program asks of it (which issues it closes, which comments
it posts). Dates are given as ages relative to now with a margin of twelve hours, so the number of whole days
the program computes does not depend on when a scenario runs.
"""

import os
import runpy
import sys
import types
from datetime import datetime, timedelta, timezone
from pathlib import Path


HERE = Path(__file__).resolve()
PROGRAM = HERE.parents[3] / "utils" / "stale.py" if len(HERE.parents) > 3 else Path("utils") / "stale.py"
if not PROGRAM.is_file():
    PROGRAM = Path("utils") / "stale.py"

BOT = "github-actions[bot]"
HUMAN = "octocat"


def days_ago(days):
    """A point in time that lies `days` whole days (and twelve hours) before now, in UTC."""
    return datetime.now(timezone.utc) - timedelta(days=days, hours=12)


class FakeUser:
    def __init__(self, login):
        self.login = login


class FakeLabel:
    def __init__(self, name):
        self.name = name


class FakeComment:
    def __init__(self, login, created_at, body=""):
        self.user = FakeUser(login)
        self.created_at = created_at
        self.updated_at = created_at
        self.body = body


class FakeIssue:
    """An issue of the in-memory GitHub, with the part of PyGithub's Issue a stale bot needs."""

    def __init__(self, number, updated, created, comments=(), labels=(), state="open"):
        self.number = number
        self.title = f"issue {number}"
        self.state = state
        self.user = FakeUser(HUMAN)
        self.pull_request = None
        self.created_at = days_ago(created)
        self.updated_at = days_ago(updated)
        self.closed_at = None
        self.label_names = list(labels)
        self.comment_list = [FakeComment(login, days_ago(age)) for login, age in comments]
        self.edits = []
        self.posted = []

    @property
    def labels(self):
        return [FakeLabel(name) for name in self.label_names]

    @property
    def comments(self):
        return len(self.comment_list)

    def get_labels(self):
        return self.labels

    def get_comments(self, *args, **kwargs):
        return list(self.comment_list)

    def edit(self, **kwargs):
        self.edits.append(kwargs)
        if "state" in kwargs:
            self.state = kwargs["state"]
        self.updated_at = datetime.now(timezone.utc)

    def create_comment(self, body):
        self.posted.append(body)
        comment = FakeComment(BOT, datetime.now(timezone.utc), body)
        self.comment_list.append(comment)
        self.updated_at = comment.created_at
        return comment

    def action(self):
        """What a run did to this issue, in one word."""
        if self.edits and self.posted:
            return "both"
        if self.edits:
            return "closed" if self.state == "closed" else "edited"
        if self.posted:
            return "commented"
        return "untouched"


def run_stale(issues, token="token-for-tests"):
    """Run utils/stale.py as __main__ against an in-memory GitHub that holds `issues`; return what it was asked."""
    log = {"tokens": [], "repos": [], "states": []}

    class Repository:
        def get_issues(self, *args, state="open", **kwargs):
            log["states"].append(state)
            return [issue for issue in issues if state == "all" or issue.state == state]

    class Token:
        def __init__(self, token):
            self.token = token

    class Github:
        def __init__(self, login_or_token=None, *args, auth=None, **kwargs):
            log["tokens"].append(login_or_token if login_or_token is not None else getattr(auth, "token", None))

        def get_repo(self, full_name_or_id, *args, **kwargs):
            log["repos"].append(full_name_or_id)
            return Repository()

    fake_github = types.SimpleNamespace(Github=Github, Auth=types.SimpleNamespace(Token=Token))
    saved_modules = {name: sys.modules[name] for name in ("github", "github.Auth") if name in sys.modules}
    saved_argv = sys.argv
    saved_token = os.environ.get("GITHUB_TOKEN")
    sys.modules["github"] = fake_github
    sys.modules["github.Auth"] = fake_github.Auth
    sys.argv = [str(PROGRAM)]
    if token is None:
        os.environ.pop("GITHUB_TOKEN", None)
    else:
        os.environ["GITHUB_TOKEN"] = token
    try:
        runpy.run_path(str(PROGRAM), run_name="__main__")
    finally:
        sys.argv = saved_argv
        for name in ("github", "github.Auth"):
            sys.modules.pop(name, None)
        sys.modules.update(saved_modules)
        if saved_token is None:
            os.environ.pop("GITHUB_TOKEN", None)
        else:
            os.environ["GITHUB_TOKEN"] = saved_token
    return log


def shown(issues, log):
    """What a run did, as plain values: per issue number the action and the state, and what GitHub was asked."""
    return {
        "actions": {issue.number: issue.action() for issue in issues},
        "states": {issue.number: issue.state for issue in issues},
        "posted": [body for issue in issues for body in issue.posted],
        "edits": [sorted(edit.items()) for issue in issues for edit in issue.edits],
        "asked": log,
    }


def scenario_no_open_issue():
    issues = []
    return shown(issues, run_stale(issues))


def scenario_only_closed_issues():
    issues = [
        FakeIssue(1, updated=60, created=90, state="closed"),
        FakeIssue(2, updated=60, created=90, comments=[(BOT, 60)], state="closed"),
    ]
    return shown(issues, run_stale(issues))


def scenario_missing_github_token():
    issues = [FakeIssue(1, updated=60, created=90)]
    return shown(issues, run_stale(issues, token=None))


def scenario_empty_github_token():
    issues = [FakeIssue(1, updated=60, created=90), FakeIssue(2, updated=60, created=90, comments=[(BOT, 60)])]
    return shown(issues, run_stale(issues, token=""))


def scenario_label_wip_with_surrounding_spaces():
    issues = [
        FakeIssue(1, updated=60, created=90, labels=[" wip "]),
        FakeIssue(2, updated=60, created=90, comments=[(BOT, 60)], labels=[" wip "]),
    ]
    return shown(issues, run_stale(issues))


def scenario_label_that_only_contains_an_exempt_name():
    issues = [
        FakeIssue(1, updated=60, created=90, labels=["wip: needs review"]),
        FakeIssue(2, updated=60, created=90, labels=["not a good first issue"]),
        FakeIssue(3, updated=60, created=90, comments=[(BOT, 60)], labels=["feature requests"]),
    ]
    return shown(issues, run_stale(issues))


def scenario_exempt_label_in_mixed_case_among_other_labels():
    issues = [
        FakeIssue(1, updated=60, created=90, labels=["bug", "GOOD FIRST ISSUE", "help wanted"]),
        FakeIssue(2, updated=60, created=90, comments=[(BOT, 60)], labels=["bug", "Feature Request"]),
        FakeIssue(3, updated=60, created=90, comments=[(BOT, 60)], labels=["bug", "wIp", "wip"]),
    ]
    return shown(issues, run_stale(issues))


def scenario_all_three_exempt_labels_on_one_issue():
    issues = [FakeIssue(1, updated=60, created=90, labels=["good first issue", "feature request", "wip"])]
    return shown(issues, run_stale(issues))


def scenario_bot_login_in_other_case():
    issues = [
        FakeIssue(1, updated=8, created=90, comments=[("GitHub-Actions[bot]", 8)]),
        FakeIssue(2, updated=30, created=90, comments=[("GITHUB-ACTIONS[BOT]", 30)]),
    ]
    return shown(issues, run_stale(issues))


def scenario_bot_login_without_bot_suffix():
    issues = [
        FakeIssue(1, updated=8, created=90, comments=[("github-actions", 8)]),
        FakeIssue(2, updated=30, created=90, comments=[("github-actions", 30)]),
    ]
    return shown(issues, run_stale(issues))


def scenario_two_bot_comments_in_a_row():
    issues = [
        FakeIssue(1, updated=8, created=90, comments=[(BOT, 40), (BOT, 8)]),
        FakeIssue(2, updated=5, created=90, comments=[(BOT, 40), (BOT, 5)]),
    ]
    return shown(issues, run_stale(issues))


def scenario_human_reply_after_bot_comment():
    issues = [
        FakeIssue(1, updated=10, created=90, comments=[(BOT, 20), (HUMAN, 10)]),
        FakeIssue(2, updated=24, created=90, comments=[(BOT, 40), (HUMAN, 24)]),
        FakeIssue(3, updated=23, created=90, comments=[(BOT, 40), (HUMAN, 23)]),
    ]
    return shown(issues, run_stale(issues))


def scenario_bot_comment_newest_but_listed_last_of_five():
    issues = [
        FakeIssue(1, updated=9, created=90, comments=[(HUMAN, 80), (HUMAN, 60), (HUMAN, 40), (HUMAN, 20), (BOT, 9)]),
        FakeIssue(2, updated=9, created=90, comments=[(BOT, 80), (HUMAN, 60), (BOT, 40), (BOT, 20), (HUMAN, 9)]),
    ]
    return shown(issues, run_stale(issues))


def scenario_bot_comment_old_and_issue_updated_since_without_comment():
    # An edit of the issue (a label, the title) is activity too: the days count from the last update.
    issues = [
        FakeIssue(1, updated=3, created=90, comments=[(BOT, 40)]),
        FakeIssue(2, updated=8, created=90, comments=[(BOT, 40)]),
        FakeIssue(3, updated=3, created=90, comments=[(HUMAN, 40)]),
        FakeIssue(4, updated=24, created=90, comments=[(HUMAN, 40)]),
    ]
    return shown(issues, run_stale(issues))


def scenario_issue_one_day_younger_than_thirty_days():
    issues = [
        FakeIssue(1, updated=29, created=29),
        FakeIssue(2, updated=29, created=29, comments=[(BOT, 29)]),
        FakeIssue(3, updated=30, created=30),
        FakeIssue(4, updated=30, created=30, comments=[(BOT, 30)]),
    ]
    return shown(issues, run_stale(issues))


def scenario_issues_updated_seven_eight_twenty_three_and_twenty_four_days_ago():
    issues = [
        FakeIssue(number, updated=updated, created=365, comments=[(login, updated)])
        for number, (updated, login) in enumerate(
            [(7, BOT), (8, BOT), (23, BOT), (24, BOT), (7, HUMAN), (8, HUMAN), (23, HUMAN), (24, HUMAN)], start=1
        )
    ]
    return shown(issues, run_stale(issues))


def scenario_three_runs_in_a_row_on_the_same_repository():
    issues = [
        FakeIssue(1, updated=60, created=90),
        FakeIssue(2, updated=60, created=90, comments=[(BOT, 60)]),
        FakeIssue(3, updated=60, created=90, labels=["wip"]),
        FakeIssue(4, updated=2, created=90),
    ]
    runs = []
    for token in ("first", "second", "third"):
        runs.append(shown(issues, run_stale(issues, token=token)))
    return runs


def scenario_run_after_a_run_that_failed_for_the_missing_token():
    issues = [FakeIssue(1, updated=60, created=90), FakeIssue(2, updated=60, created=90, comments=[(BOT, 60)])]
    failure = None
    try:
        run_stale(issues, token=None)
    except KeyError as error:
        failure = ["KeyError", list(error.args)]
    after_failure = shown(issues, {})
    return [failure, after_failure, shown(issues, run_stale(issues, token="given"))]


def scenario_twenty_stale_issues_in_one_run():
    issues = [FakeIssue(number, updated=30 + number, created=100 + number) for number in range(1, 21)]
    return shown(issues, run_stale(issues))
