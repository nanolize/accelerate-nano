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
Tests of the program utils/stale.py, run the way a user runs it (as __main__).

The program talks to GitHub through the third-party PyGithub client (`from github import Github`), which needs
the network. The tests therefore put an in-memory GitHub in the place of that client for the time of one run: a
repository with a few issues, which records what the program asks of it (which issues it closes, which comments
it posts). Dates are given as ages relative to now with a margin of twelve hours, so the number of whole days
the program computes does not depend on when the test runs.
"""

import os
import runpy
import sys
import types
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest


HERE = Path(__file__).resolve()
PROGRAM = HERE.parents[3] / "utils" / "stale.py" if len(HERE.parents) > 3 else Path("utils") / "stale.py"
if not PROGRAM.is_file():
    PROGRAM = Path("utils") / "stale.py"

BOT = "github-actions[bot]"
HUMAN = "octocat"

STALE_COMMENT = (
    "This issue has been automatically marked as stale because it has not had "
    "recent activity. If you think this still needs to be addressed "
    "please comment on this thread.\n\nPlease note that issues that do not follow the "
    "[contributing guidelines](https://github.com/huggingface/accelerate/blob/main/CONTRIBUTING.md) "
    "are likely to be ignored."
)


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


def test_closes_issue_whose_last_comment_is_the_bots_after_more_than_seven_days():
    issue = FakeIssue(1, updated=8, created=40, comments=[(HUMAN, 35), (BOT, 8)])

    run_stale([issue])

    assert issue.edits == [{"state": "closed"}]
    assert issue.state == "closed"
    assert issue.posted == []


def test_marks_inactive_issue_as_stale_with_the_exact_comment():
    issue = FakeIssue(2, updated=24, created=40)

    run_stale([issue])

    assert issue.posted == [STALE_COMMENT]
    assert issue.edits == []
    assert issue.state == "open"


def test_asks_github_for_the_open_issues_of_the_accelerate_repository_with_the_token():
    closed = FakeIssue(3, updated=60, created=90, comments=[(BOT, 60)], state="closed")
    closed_without_comment = FakeIssue(4, updated=60, created=90, state="closed")
    opened = FakeIssue(5, updated=60, created=90)

    log = run_stale([closed, closed_without_comment, opened], token="ghp_secret")

    assert log["tokens"] == ["ghp_secret"]
    assert log["repos"] == ["huggingface/accelerate"]
    assert log["states"] == ["open"]
    assert closed.action() == "untouched"
    assert closed_without_comment.action() == "untouched"
    assert opened.posted == [STALE_COMMENT]


def test_repository_without_open_issues_is_asked_once_and_nothing_else_happens():
    log = run_stale([])

    assert log["repos"] == ["huggingface/accelerate"]
    assert log["states"] == ["open"]
    assert len(log["tokens"]) == 1


@pytest.mark.parametrize(
    "updated, created, expected",
    [
        (7, 40, "untouched"),  # seven days of inactivity are not more than seven
        (8, 40, "closed"),
        (8, 29, "untouched"),  # younger than thirty days
        (8, 30, "closed"),  # thirty days old is old enough
        (24, 29, "untouched"),
        (30, 30, "closed"),  # closing comes before a second stale comment
        (400, 800, "closed"),
        (0, 0, "untouched"),
    ],
)
def test_closing_thresholds_when_the_bot_commented_last(updated, created, expected):
    issue = FakeIssue(10, updated=updated, created=created, comments=[(BOT, updated)])

    run_stale([issue])

    assert issue.action() == expected
    assert issue.posted == []
    assert issue.edits == ([{"state": "closed"}] if expected == "closed" else [])


@pytest.mark.parametrize(
    "updated, created, expected",
    [
        (23, 40, "untouched"),  # twenty-three days of inactivity are not more than twenty-three
        (24, 40, "commented"),
        (24, 29, "untouched"),  # younger than thirty days
        (24, 30, "commented"),
        (30, 30, "commented"),
        (8, 40, "untouched"),  # only the bot's comment shortens the wait to seven days
        (400, 800, "commented"),
        (0, 0, "untouched"),
    ],
)
@pytest.mark.parametrize("commenter", [None, HUMAN], ids=["no_comment", "human_comment"])
def test_stale_comment_thresholds_when_the_bot_did_not_comment_last(updated, created, expected, commenter):
    comments = [] if commenter is None else [(commenter, updated)]
    issue = FakeIssue(11, updated=updated, created=created, comments=comments)

    run_stale([issue])

    assert issue.action() == expected
    assert issue.edits == []
    assert issue.posted == ([STALE_COMMENT] if expected == "commented" else [])


@pytest.mark.parametrize(
    "label",
    ["good first issue", "feature request", "wip", "WIP", "Good First Issue", "Feature Request"],
)
def test_exempt_labels_protect_an_issue_whatever_their_case(label):
    to_close = FakeIssue(20, updated=8, created=40, comments=[(BOT, 8)], labels=[label])
    to_mark = FakeIssue(21, updated=60, created=90, labels=["bug", label])
    bot_long_ago = FakeIssue(22, updated=60, created=90, comments=[(BOT, 60)], labels=[label, "bug"])

    run_stale([to_close, to_mark, bot_long_ago])

    assert [issue.action() for issue in (to_close, to_mark, bot_long_ago)] == ["untouched"] * 3
    assert [issue.state for issue in (to_close, to_mark, bot_long_ago)] == ["open"] * 3


@pytest.mark.parametrize("labels", [["bug"], ["wip-later"], ["first issue", "request"], ["bug", "enhancement"]])
def test_other_labels_do_not_protect_an_issue(labels):
    to_close = FakeIssue(23, updated=8, created=40, comments=[(BOT, 8)], labels=labels)
    to_mark = FakeIssue(24, updated=60, created=90, labels=labels)

    run_stale([to_close, to_mark])

    assert to_close.edits == [{"state": "closed"}]
    assert to_close.posted == []
    assert to_mark.posted == [STALE_COMMENT]
    assert to_mark.edits == []


def test_the_latest_comment_decides_not_the_order_github_lists_them_in():
    # GitHub hands the comments over in no useful order: the newest one is what counts.
    bot_is_latest = FakeIssue(30, updated=10, created=90, comments=[(BOT, 10), (HUMAN, 50), (HUMAN, 70)])
    human_is_latest = FakeIssue(31, updated=10, created=90, comments=[(HUMAN, 10), (HUMAN, 70), (BOT, 50)])
    human_is_latest_and_old = FakeIssue(32, updated=30, created=90, comments=[(HUMAN, 70), (HUMAN, 30), (BOT, 50)])
    bot_listed_second = FakeIssue(33, updated=9, created=90, comments=[(HUMAN, 20), (BOT, 9), (HUMAN, 80)])

    run_stale([bot_is_latest, human_is_latest, human_is_latest_and_old, bot_listed_second])

    assert bot_is_latest.edits == [{"state": "closed"}]
    assert bot_is_latest.posted == []
    assert human_is_latest.action() == "untouched"
    assert human_is_latest_and_old.posted == [STALE_COMMENT]
    assert human_is_latest_and_old.edits == []
    assert bot_listed_second.edits == [{"state": "closed"}]


def test_only_the_github_actions_bot_counts_as_the_bot():
    other_bot = FakeIssue(40, updated=8, created=40, comments=[("dependabot[bot]", 8)])
    plain_name = FakeIssue(41, updated=8, created=40, comments=[("github-actions", 8)])
    the_bot = FakeIssue(42, updated=8, created=40, comments=[(BOT, 8)])

    run_stale([other_bot, plain_name, the_bot])

    assert other_bot.action() == "untouched"
    assert plain_name.action() == "untouched"
    assert the_bot.action() == "closed"


def test_every_open_issue_of_one_run_is_judged_on_its_own():
    issues = [
        FakeIssue(50, updated=1, created=2),
        FakeIssue(51, updated=24, created=31),
        FakeIssue(52, updated=8, created=31, comments=[(HUMAN, 20), (BOT, 8)]),
        FakeIssue(53, updated=100, created=200, labels=["wip"]),
        FakeIssue(54, updated=100, created=200, comments=[(BOT, 100)], state="closed"),
        FakeIssue(55, updated=7, created=31, comments=[(BOT, 7)]),
        FakeIssue(56, updated=100, created=200, comments=[(HUMAN, 100)], labels=["bug"]),
    ]

    log = run_stale(issues)

    assert {issue.number: issue.action() for issue in issues} == {
        50: "untouched",
        51: "commented",
        52: "closed",
        53: "untouched",
        54: "untouched",
        55: "untouched",
        56: "commented",
    }
    assert {issue.number: issue.state for issue in issues} == {
        50: "open",
        51: "open",
        52: "closed",
        53: "open",
        54: "closed",
        55: "open",
        56: "open",
    }
    assert sum(len(issue.posted) for issue in issues) == 2
    assert sum(len(issue.edits) for issue in issues) == 1
    assert log["repos"] == ["huggingface/accelerate"]


def test_a_second_run_right_after_the_first_does_nothing_more():
    # The in-memory GitHub does what GitHub does: a posted comment is the bot's, and it and a closing count as
    # activity of now.
    marked = FakeIssue(60, updated=24, created=40)
    closed = FakeIssue(61, updated=8, created=40, comments=[(BOT, 8)])
    quiet = FakeIssue(62, updated=3, created=40, comments=[(BOT, 3)])
    issues = [marked, closed, quiet]

    first = run_stale(issues)

    assert [issue.action() for issue in issues] == ["commented", "closed", "untouched"]
    assert marked.comments == 1
    assert marked.get_comments()[0].user.login == BOT

    second = run_stale(issues)

    # The issue marked a moment ago waits for its seven days, the closed one is no longer among the open ones.
    assert marked.posted == [STALE_COMMENT]
    assert marked.edits == []
    assert marked.state == "open"
    assert closed.edits == [{"state": "closed"}]
    assert closed.posted == []
    assert quiet.action() == "untouched"
    assert first["repos"] == second["repos"] == ["huggingface/accelerate"]
    assert first["states"] == second["states"] == ["open"]


def test_without_a_token_in_the_environment_the_program_fails_and_touches_no_issue():
    to_mark = FakeIssue(70, updated=60, created=90)
    to_close = FakeIssue(71, updated=60, created=90, comments=[(BOT, 60)])

    with pytest.raises(KeyError) as raised:
        run_stale([to_mark, to_close], token=None)

    assert "GITHUB_TOKEN" in str(raised.value)
    assert to_mark.action() == "untouched"
    assert to_close.action() == "untouched"
    assert to_close.state == "open"

    # With the token given, the same repository is then handled.
    log = run_stale([to_mark, to_close], token="now-there-is-one")

    assert log["tokens"] == ["now-there-is-one"]
    assert to_mark.posted == [STALE_COMMENT]
    assert to_close.edits == [{"state": "closed"}]
