import csv
import json
from urllib.error import HTTPError

import numpy as np
import pytest

from benchmark import data, run_rules
from benchmark.score import compare, mcnemar_one_sided, score
from benchmark.select_stars import STARS, TABLE, read_table, select

LABELS = {str(i): "planet" if i < 20 else "false_alarm" for i in range(40)}


def test_star_list_is_exactly_what_the_rule_selects():
    with open(STARS, newline="") as f:
        assert list(csv.DictReader(f)) == select(read_table())


def test_splits_are_balanced_and_do_not_overlap():
    tuning, heldout = data.read_stars("tuning"), data.read_stars("heldout")
    assert not {s["kepid"] for s in tuning} & {s["kepid"] for s in heldout}
    for split, each in ((tuning, 8), (heldout, 20)):
        assert [s["label"] for s in split].count("planet") == each
        assert len(split) == 2 * each


def test_vetting_flags_are_not_in_the_saved_table():
    with open(TABLE) as f:
        header = f.readline()
    assert "fpflag" not in header and "score" not in header and "pdisposition" not in header


def test_score_counts_undecided_as_wrong():
    verdicts = {**LABELS, "0": "undecided", "39": "undecided", "20": "planet"}
    s = score(verdicts, LABELS)
    assert (s["tp"], s["fn"], s["tn"], s["fp"], s["correct"]) == (19, 1, 18, 2, 37)
    with pytest.raises(ValueError):
        score({"0": "planet"}, LABELS)


def wrong_on(ids):
    return {s: ("undecided" if int(s) in ids else lab) for s, lab in LABELS.items()}


def test_pass_mark():
    assert mcnemar_one_sided(5, 0) == pytest.approx(1 / 32)
    # Five better, none worse: just passes. Four better: fails.
    assert compare(LABELS, wrong_on(range(5)), LABELS)["passes"]
    assert not compare(LABELS, wrong_on(range(4)), LABELS)["passes"]
    # Six better and one worse is a margin of five, but not significant.
    close = compare(wrong_on([30]), wrong_on(range(6)), LABELS)
    assert close["extra_correct"] == 5 and not close["passes"]


def test_download_resumes_and_remembers_missing_files(tmp_path):
    asked = []

    def fake_archive(url):
        asked.append(url)
        return None if data.STAMPS[4] in url else b"SIMPLE made-up file"

    stars = [{"kepid": "757076"}]
    first = data.download(stars, tmp_path, max_files=4, max_mb=1, get=fake_archive, pause=0)
    assert (first["fetched"], first["still_to_fetch"], first["not_in_archive"]) == (4, 2, 1)
    second = data.download(stars, tmp_path, max_files=99, max_mb=1, get=fake_archive, pause=0)
    assert (second["fetched"], second["still_to_fetch"]) == (2, 0)
    assert len(asked) == len(set(asked)) == 6
    assert not list(tmp_path.glob("*.part"))


def test_download_stops_at_the_size_limit(tmp_path):
    out = data.download([{"kepid": "1"}], tmp_path, 99, 0.001,
                        get=lambda url: b"x" * 600, pause=0)
    assert (out["fetched"], out["still_to_fetch"]) == (2, 4)


def busy(code, retry_after="5"):
    return HTTPError("https://example.org", code, "made up", {"Retry-After": retry_after}, None)


def archive_with(*replies):
    replies = list(replies)

    def archive(url):
        reply = replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply

    return archive


def test_busy_archive_is_retried_after_waiting():
    waits = []
    archive = archive_with(busy(503), OSError("dropped"), b"file")
    assert data.patiently("u", archive, waits.append) == b"file"
    assert waits == [15, 45]


def test_an_archive_that_stays_busy_ends_the_batch(tmp_path):
    with pytest.raises(data.ArchiveBusy):
        data.patiently("u", archive_with(*[busy(503)] * 3), lambda s: None)
    with pytest.raises(data.ArchiveBusy, match="600"):
        data.patiently("u", archive_with(busy(503, "600")), lambda s: pytest.fail("no wait"))
    get = archive_with(b"file", data.ArchiveBusy("made up"))  # a third request would fail
    out = data.download([{"kepid": "1"}], tmp_path, 99, 1, get=get, pause=0)
    assert (out["fetched"], out["still_to_fetch"]) == (1, 5)
    assert out["stopped_by"].startswith("archive busy")


def test_download_stops_itself_after_the_time_limit(tmp_path):
    seconds = iter(range(0, 10_000, 200))
    out = data.download([{"kepid": "1"}], tmp_path, 99, 1, get=lambda url: b"file", pause=0,
                        max_minutes=7, clock=lambda: next(seconds))
    assert (out["fetched"], out["stopped_by"]) == (2, "time limit")


def test_refusal_is_not_retried():
    def archive(url):
        raise busy(403)

    with pytest.raises(HTTPError):
        data.patiently("u", archive, lambda s: pytest.fail("should not wait"))


def test_reads_kepler_files_and_drops_bad_readings(tmp_path):
    from astropy.io import fits

    for quarter in (3, 5):
        n = 50
        flux = np.full(n, 1000.0 * quarter, dtype="f4")
        flux[3] = np.nan
        quality = np.zeros(n, dtype="i4")
        quality[7] = 128
        head = fits.PrimaryHDU()
        head.header["KEPLERID"], head.header["QUARTER"] = 757076, quarter
        table = fits.BinTableHDU.from_columns([
            fits.Column("TIME", "D", array=np.arange(n) / 48 + 100 * quarter),
            fits.Column("PDCSAP_FLUX", "E", array=flux),
            fits.Column("SAP_QUALITY", "J", array=quality),
        ])
        fits.HDUList([head, table]).writeto(tmp_path / data.file_name("757076", quarter))
    lc = data.read_star("757076", tmp_path)
    assert len(lc.time) == 96
    assert set(lc.quarter) == {3, 5}
    with pytest.raises(FileNotFoundError):
        data.read_star("1", tmp_path)


def test_heldout_run_needs_a_committed_unchanged_freeze(monkeypatch):
    committed = {"text": ""}
    monkeypatch.setattr(
        run_rules, "git", lambda *a: committed["text"] if a[0] == "show" else "abc123")
    with pytest.raises(SystemExit, match="no freeze"):
        run_rules.require_frozen()
    settings = run_rules.current_settings()
    committed["text"] = json.dumps(settings)
    assert run_rules.require_frozen() == "abc123"
    settings["thresholds"]["min_snr"] = 1
    committed["text"] = json.dumps(settings)
    with pytest.raises(SystemExit, match="changed since"):
        run_rules.require_frozen()
