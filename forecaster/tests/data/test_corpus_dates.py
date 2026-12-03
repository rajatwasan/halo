"""Publication dates must be explicit and safe at a UTC forecast cutoff."""

from datetime import date

import pytest

from forecaster.data.corpus.dates import parse_published


@pytest.mark.parametrize(
    ("meta", "html", "expected"),
    [
        ({"published_date": "2026-03-01"}, None, date(2026, 3, 1)),
        ({"publishedTime": "2026-03-01T12:00:00Z"}, None, date(2026, 3, 1)),
        ({"datePublished": "2026-03-01T23:30:00-03:00"}, None, date(2026, 3, 2)),
        ({"published": "Sun, 01 Mar 2026 23:30:00 -0300"}, None, date(2026, 3, 2)),
        ({"seendate": "20260301T120000Z"}, None, date(2026, 3, 1)),
        ({"metadata": {"publishedTime": "2026-03-01"}}, None, date(2026, 3, 1)),
        ({}, '<meta content="2026-03-01T12:00:00Z" property="article:published_time">', date(2026, 3, 1)),
        ({}, '<META NAME="datePublished" CONTENT="2026-03-01">', date(2026, 3, 1)),
        (
            {},
            '<script type="application/ld+json">{"@graph":[{"datePublished":"2026-03-01"}]}</script>',
            date(2026, 3, 1),
        ),
        ({"published_date": "garbage"}, None, None),
        ({}, "<p>Published 2026-03-01</p>", None),
        ({"dateModified": "2026-03-01"}, None, None),
        ({"published_date": "2026-02-30"}, None, None),
        ({"published_date": "2026-03-01T12:00:00"}, None, None),
        ({"published": "Sun, 01 Mar 2026 12:00:00 XYZ"}, None, None),
        ({"published_date": 1772366400}, None, None),
    ],
)
def test_parse_published_variants(meta, html, expected):
    assert parse_published(meta, html) == expected


def test_parse_published_uses_latest_conflicting_publication():
    assert parse_published(
        {"published_date": "2026-03-01"},
        '<meta property="article:published_time" content="2026-03-03">',
    ) == date(2026, 3, 3)


def test_parse_published_guards_updated_article():
    assert parse_published({"datePublished": "2026-03-01", "dateModified": "2026-03-05"}, None) == date(2026, 3, 5)


def test_parse_published_drops_conflicting_malformed_signal():
    assert parse_published({"datePublished": "2026-03-01", "published_date": "garbage"}, None) is None


def test_parse_published_ignores_unrelated_jsonld_dates():
    html = '<script type="application/ld+json">{"startDate":"2026-03-01"}</script>'
    assert parse_published({}, html) is None


@pytest.mark.parametrize(
    "html",
    [
        '<time itemprop="dateModified" datetime="2026-03-02T12:00:00Z">Updated</time>',
        '<span itemprop="dateModified" content="2026-03-02T12:00:00Z">Updated</span>',
        '<meta property="og:updated_time" content="2026-03-02T12:00:00Z">',
        '<meta name="dcterms.modified" content="2026-03-02T12:00:00Z">',
    ],
)
def test_standard_update_metadata_guards_old_publication(html):
    assert parse_published({"seendate": "20260228T120000Z"}, html) == date(2026, 3, 2)


def test_microdata_publication_is_recognized():
    html = '<time itemprop="datePublished" datetime="2026-02-28T23:30:00-03:00">Published</time>'
    assert parse_published({}, html) == date(2026, 3, 1)
