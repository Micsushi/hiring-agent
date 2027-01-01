from pathlib import Path

import score
from models import JSONResume


def test_score_reuses_only_matching_pdf_and_active_configuration(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(score, "DEVELOPMENT_MODE", True)
    provider = {
        "base_url": "https://fixture.invalid/v1",
        "api_key": "synthetic-key",
        "structured_output": "json_schema",
        "extra_body": {"max_tokens": 100},
    }
    monkeypatch.setattr(score, "provider_for", lambda _: provider, raising=False)
    extracted, enriched, evaluated = [], [], []
    profile_override = None

    def extract(_, path):
        name = Path(path).read_text(encoding="utf-8")
        extracted.append(name)
        return JSONResume(
            basics={
                "name": name,
                "profiles": [
                    {
                        "network": "GitHub",
                        "url": f"https://github.invalid/{profile_override or name}",
                    }
                ],
            }
        )

    def enrich(url):
        enriched.append(url)
        return {"profile": {"url": url}}

    def evaluate(resume, github_data):
        evaluated.append((resume.basics.name, github_data["profile"]["url"]))
        return "synthetic score"

    monkeypatch.setattr(score.PDFHandler, "__init__", lambda _: None)
    monkeypatch.setattr(score.PDFHandler, "extract_json_from_pdf", extract)
    monkeypatch.setattr(score, "fetch_and_display_github_info", enrich)
    monkeypatch.setattr(score, "_evaluate_resume", evaluate)
    monkeypatch.setattr(score, "print_evaluation_results", lambda *_: None)
    monkeypatch.setattr(score, "transform_evaluation_response", lambda **_: {"fixture": 1})

    Path("cache").mkdir()
    Path("cache/resumecache_resume.json").write_text('{"basics":{"name":"legacy"}}')
    Path("cache/githubcache_resume.json").write_text('{"profile":{"url":"legacy"}}')
    Path("first").mkdir()
    Path("second").mkdir()
    a = Path("first/resume.pdf")
    b = Path("second/resume.pdf")
    a.write_text("alpha", encoding="utf-8")
    b.write_text("beta", encoding="utf-8")
    renamed = Path("identical.pdf")
    renamed.write_bytes(a.read_bytes())

    for path in (a, renamed, b):
        assert score.main(path) == "synthetic score"
    assert extracted == ["alpha", "beta"]
    assert enriched == ["https://github.invalid/alpha", "https://github.invalid/beta"]

    b.write_text("gamma", encoding="utf-8")
    assert score.main(b) == "synthetic score"

    provider["structured_output"] = "json_object"
    assert score.main(b) == "synthetic score"

    # A valid extraction regenerated for the same inputs can select a new profile.
    Path(f"cache/score-inputs-v2/resumecache_{score._score_cache_key(b)}.json").unlink()
    profile_override = "different-profile"
    assert score.main(b) == "synthetic score"
    assert score.main(b) == "synthetic score"

    assert extracted == ["alpha", "beta", "gamma", "gamma", "gamma"]
    assert enriched == [
        "https://github.invalid/alpha",
        "https://github.invalid/beta",
        "https://github.invalid/gamma",
        "https://github.invalid/gamma",
        "https://github.invalid/different-profile",
    ]
    assert evaluated == list(
        zip(
            ["alpha", "alpha", "beta", "gamma", "gamma", "gamma", "gamma"],
            [enriched[0], enriched[0], *enriched[1:], enriched[-1]],
        )
    )
    assert len(Path("resume_evaluations.csv").read_text().splitlines()) == 8
