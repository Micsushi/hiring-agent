import io
from contextlib import redirect_stdout

import pytest

import github


@pytest.mark.parametrize(("max_repos", "limit"), [(3, 3), (100, 100), (200, 100)])
def test_repository_enrichment_honors_page_limit(monkeypatch, max_repos, limit):
    requests = []

    def fetch(url, params=None):
        requests.append((url, params))
        if params:
            return 200, [
                {"name": f"repo-{index}", "stargazers_count": index}
                for index in range(240)
            ]
        return 200, [{"login": "fixture-owner", "contributions": 1}]

    monkeypatch.setattr(github, "_fetch_github_api", fetch)
    projects = github.fetch_all_github_repos("fixture-owner", max_repos)

    assert requests == [
        (
            "https://api.github.com/users/fixture-owner/repos",
            {"sort": "updated", "per_page": limit, "type": "all"},
        ),
        *[
            (
                f"https://api.github.com/repos/fixture-owner/repo-{index}/contributors",
                None,
            )
            for index in range(limit)
        ],
    ]
    assert [project["name"] for project in projects] == [
        f"repo-{index}" for index in reversed(range(limit))
    ]


@pytest.mark.parametrize("max_repos", [0, -1])
def test_nonpositive_repository_limit_avoids_requests(monkeypatch, max_repos):
    def fetch(*args, **kwargs):
        pytest.fail("A nonpositive limit must avoid GitHub requests")

    monkeypatch.setattr(github, "_fetch_github_api", fetch)
    assert github.fetch_all_github_repos("fixture-owner", max_repos) == []


@pytest.mark.parametrize(
    ("encoding", "status_marker"), [("cp1252", r"\u2705"), ("utf-8", "✅")]
)
def test_status_output_keeps_successful_repository_results(
    monkeypatch, encoding, status_marker
):
    def fetch(url, params=None):
        if params:
            return 200, [{"name": "fixture-repo", "stargazers_count": 1}]
        return 200, [{"login": "fixture-owner", "contributions": 1}]

    monkeypatch.setattr(github, "_fetch_github_api", fetch)
    with io.BytesIO() as output, io.TextIOWrapper(
        output, encoding=encoding, errors="strict"
    ) as stream:
        with redirect_stdout(stream):
            projects = github.fetch_all_github_repos("fixture-owner", max_repos=1)
        stream.flush()
        assert f"{status_marker} Found 1 repositories" in output.getvalue().decode(
            encoding
        )
    assert [p["name"] for p in projects] == ["fixture-repo"]
