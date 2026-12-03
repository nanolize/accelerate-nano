# Copyright 2022 The HuggingFace Team, the AllenNLP library authors. All rights reserved.
# Licensed under the Apache License, Version 2.0; see the LICENSE file.
import os
from datetime import datetime as dt
from datetime import timezone

from github import Github


LABELS_TO_EXEMPT = [
    "good first issue",
    "feature request",
    "wip",
]


def main():
    repo = Github(os.environ["GITHUB_TOKEN"]).get_repo("huggingface/accelerate")
    for issue in repo.get_issues(state="open"):
        last_comment = max(issue.get_comments(), key=lambda comment: comment.created_at, default=None)
        now = dt.now(timezone.utc)
        days_since_updated = (now - issue.updated_at).days
        days_since_creation = (now - issue.created_at).days
        # An issue the bot already marked as stale is closed after a week without activity.
        marked = last_comment is not None and last_comment.user.login == "github-actions[bot]"
        if (
            days_since_updated > (7 if marked else 23)
            and days_since_creation >= 30
            and not any(label.name.lower() in LABELS_TO_EXEMPT for label in issue.get_labels())
        ):
            if marked:
                issue.edit(state="closed")
            else:
                issue.create_comment(
                    "This issue has been automatically marked as stale because it has not had "
                    "recent activity. If you think this still needs to be addressed "
                    "please comment on this thread.\n\nPlease note that issues that do not follow the "
                    "[contributing guidelines](https://github.com/huggingface/accelerate/blob/main/CONTRIBUTING.md) "
                    "are likely to be ignored."
                )


if __name__ == "__main__":
    main()
