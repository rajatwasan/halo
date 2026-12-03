"""Extract explicit publication dates while guarding conflicting and updated content."""

import json
import re
from datetime import UTC, date, datetime
from email.utils import parsedate_to_datetime
from html.parser import HTMLParser

PUBLICATION_KEYS = frozenset(
    {
        "published",
        "publisheddate",
        "publishedtime",
        "publishedat",
        "datepublished",
        "publicationdate",
        "pubdate",
        "articlepublishedtime",
        "seendate",
    }
)
MODIFICATION_KEYS = frozenset(
    {
        "datemodified",
        "modifiedtime",
        "modifieddate",
        "articlemodifiedtime",
        "lastmodified",
        "ogupdatedtime",
        "dctermsmodified",
        "dcmodified",
    }
)


def _collect_dates(value: object, publication: list, modification: list) -> None:
    if isinstance(value, dict):
        for key, item in value.items():
            normalized = re.sub(r"[^a-z]", "", str(key).lower())
            if normalized in PUBLICATION_KEYS | MODIFICATION_KEYS:
                target = publication if normalized in PUBLICATION_KEYS else modification
                items = item if isinstance(item, list) else [item]
                target.extend(candidate for candidate in items if candidate is not None and candidate != "")
            elif isinstance(item, (dict, list)):
                _collect_dates(item, publication, modification)
    elif isinstance(value, list):
        for item in value:
            _collect_dates(item, publication, modification)


class _ArticleDates(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.publication = []
        self.modification = []
        self.invalid_json = False
        self.json_parts = None

    def handle_starttag(self, tag, attrs):
        attributes = dict(attrs)
        for name in ("property", "name", "itemprop"):
            if attributes.get(name):
                value = attributes.get("datetime") or attributes.get("content")
                for key in attributes[name].split():
                    _collect_dates({key: value}, self.publication, self.modification)
        if tag == "script" and attributes.get("type", "").lower() == "application/ld+json":
            self.json_parts = []

    def handle_data(self, data):
        if self.json_parts is not None:
            self.json_parts.append(data)

    def handle_endtag(self, tag):
        if tag == "script" and self.json_parts is not None:
            try:
                data = json.loads("".join(self.json_parts))
            except (ValueError, TypeError):
                self.invalid_json = True
            else:
                _collect_dates(data, self.publication, self.modification)
            self.json_parts = None


def _parse_date(value: object) -> date | None:
    try:
        if isinstance(value, datetime):
            timestamp = value
        elif isinstance(value, date):
            return value
        elif not isinstance(value, str):
            return None
        else:
            value = value.strip()
            if re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
                return date.fromisoformat(value)
            if re.fullmatch(r"\d{8}T\d{6}Z", value):
                return datetime.strptime(value, "%Y%m%dT%H%M%SZ").date()
            if re.match(r"\d{4}-\d{2}-\d{2}[T ]", value):
                timestamp = datetime.fromisoformat(value)
            else:
                timestamp = parsedate_to_datetime(value)
        if timestamp.tzinfo is None or timestamp.utcoffset() is None:
            return None
        return timestamp.astimezone(UTC).date()
    except (ValueError, TypeError, OverflowError):
        return None


def parse_published(meta: dict, html: str | None) -> date | None:
    """Return the latest explicit publication/update UTC date, or None on uncertain evidence."""
    publication = []
    modification = []
    _collect_dates(meta, publication, modification)
    if html:
        parser = _ArticleDates()
        parser.feed(html)
        parser.close()
        if parser.invalid_json or parser.json_parts is not None:
            return None
        publication.extend(parser.publication)
        modification.extend(parser.modification)
    if not publication:
        return None
    parsed = [_parse_date(value) for value in publication + modification]
    if any(value is None for value in parsed):
        return None
    return max(parsed)
