"""The README figure and website chart are generated from the metrics log."""

import json
import os
import xml.dom.minidom

from scripts import make_figures

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_metrics_log_has_two_folds_with_rising_pearson():
    folds = make_figures.parse_metrics()
    assert sorted(folds) == [1, 2]
    for rows in folds.values():
        pearson = [r["pearson"] for r in rows]
        # main_cv.py logs a line only when Pearson improves, so the sequence must rise.
        assert pearson == sorted(pearson)
        assert [r["epoch"] for r in rows] == sorted(r["epoch"] for r in rows)


def test_reported_best_results_match_the_log():
    best = make_figures.best_rows(make_figures.parse_metrics())
    assert (best[2]["epoch"], round(best[2]["pearson"], 2), round(best[2]["rmse"], 2)) == (29, 0.73, 1.48)
    assert (best[1]["epoch"], round(best[1]["pearson"], 2)) == (26, 0.70)


def test_svg_is_well_formed():
    svg = make_figures.build_svg(make_figures.parse_metrics())
    xml.dom.minidom.parseString(svg)


def test_committed_outputs_are_up_to_date():
    """If this fails, run ``python scripts/make_figures.py`` and commit the result."""
    folds = make_figures.parse_metrics()
    with open(os.path.join(ROOT, "docs", "training-curves.svg"), encoding="utf-8") as handle:
        assert handle.read() == make_figures.build_svg(folds)
    with open(os.path.join(ROOT, "website", "metrics-data.js"), encoding="utf-8") as handle:
        assert handle.read() == make_figures.web_data_js(folds)
    payload = make_figures.web_data_js(folds).split("= ", 1)[1].rstrip(";\n")
    assert set(json.loads(payload)["folds"]) == {"1", "2"}


def test_website_shows_the_logged_numbers():
    """The hand-written HTML must agree with the metrics log (it once did not)."""
    with open(os.path.join(ROOT, "website", "index.html"), encoding="utf-8") as handle:
        html = handle.read()
    best = make_figures.best_rows(make_figures.parse_metrics())
    for row in best.values():
        for key in ("pearson", "spearman", "rmse", "mae"):
            assert f"{row[key]:.4f}" in html, f"{key} {row[key]:.4f} missing from the results table"
    top = best[2]
    for key in ("pearson", "spearman", "rmse", "mae"):
        assert f'<span class="metric-value">{top[key]:.3f}</span>' in html
