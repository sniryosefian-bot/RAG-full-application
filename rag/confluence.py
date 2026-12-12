"""
Confluence as a knowledge-base source.

Syncs whole spaces, or a page with all its sub-pages, into the knowledge
base: new pages are added, changed pages (new version) are re-indexed,
deleted pages are removed, unchanged pages are skipped. Images on the pages
are downloaded and described like images in uploaded files.

Works with Confluence Cloud (https://<site>.atlassian.net/wiki, e-mail + API
token) and Confluence Server / Data Center (base URL + personal access token).
Only the REST API v1 content search (CQL) is used, which both support.
"""

import re
import time
from dataclasses import dataclass, field
from urllib.parse import urljoin, urlparse

import requests

from rag.loaders import _Images, html_to_markdown

PAGE_SIZE = 25
MAX_IMAGE_BYTES = 20 * 1024 * 1024
RETRIES = 4


class ConfluenceError(Exception):
    pass


@dataclass
class Page:
    id: str
    title: str
    version: int
    space: str
    url: str


@dataclass
class SyncResult:
    added: list = field(default_factory=list)
    updated: list = field(default_factory=list)
    unchanged: int = 0
    empty: int = 0  # pages with no content (e.g. parent pages that only hold sub-pages)
    removed: list = field(default_factory=list)
    failed: list = field(default_factory=list)  # (title, error)

    def summary(self):
        parts = [f"{len(self.added)} added", f"{len(self.updated)} updated",
                 f"{self.unchanged} unchanged", f"{len(self.removed)} removed"]
        if self.empty:
            parts.append(f"{self.empty} empty pages skipped")
        if self.failed:
            parts.append(f"{len(self.failed)} failed")
        return ", ".join(parts)


def doc_id_for(page_id):
    return f"cf-{page_id}"


def normalize_base_url(url):
    url = url.strip().rstrip("/")
    parsed = urlparse(url)
    if parsed.netloc.endswith(".atlassian.net") and not parsed.path.startswith("/wiki"):
        url = f"{parsed.scheme}://{parsed.netloc}/wiki"
    return url


def parse_source(source):
    """
    "SPACEKEY" -> ("space", "SPACEKEY"); a page URL or page id -> ("page", id).
    Understands Cloud URLs (/spaces/KEY/pages/123/Title), Server URLs
    (/pages/viewpage.action?pageId=123) and space URLs (/spaces/KEY, /display/KEY).
    """
    source = source.strip()
    if re.fullmatch(r"\d+", source):
        return "page", source
    if "://" not in source:
        if not re.fullmatch(r"~?[\w.-]+", source):
            raise ConfluenceError(f"Not a space key or page URL: {source}")
        return "space", source
    parsed = urlparse(source)
    page = re.search(r"/pages/(\d+)", parsed.path) or re.search(r"(?:^|&)pageId=(\d+)", parsed.query)
    if page:
        return "page", page.group(1)
    space = re.search(r"/(?:spaces|display)/([^/]+)/?$", parsed.path)
    if space:
        return "space", space.group(1)
    raise ConfluenceError(
        f"Can't tell which page this is: {source}. Open the page and copy the URL that contains its page id "
        "(for Server: Page information shows ...pageId=123)."
    )


def source_key(source):
    kind, value = parse_source(source)
    return f"{kind}:{value}"


class ConfluenceClient:
    def __init__(self, base_url, username="", token="", verify_ssl="true", session=None):
        if not base_url:
            raise ConfluenceError("CONFLUENCE_URL is not set.")
        if not token:
            raise ConfluenceError("CONFLUENCE_TOKEN is not set.")
        self.base_url = normalize_base_url(base_url)
        self.api = f"{self.base_url}/rest/api"
        self.host = urlparse(self.base_url).netloc
        self.session = session or requests.Session()
        if username:  # Cloud: e-mail + API token
            self.session.auth = (username, token)
        else:  # Server / Data Center: personal access token
            self.session.headers["Authorization"] = f"Bearer {token}"
        self.session.headers["Accept"] = "application/json"
        verify = str(verify_ssl).strip()
        self.session.verify = {"true": True, "false": False}.get(verify.lower(), verify)

    @classmethod
    def from_settings(cls, settings):
        return cls(settings.confluence_url, settings.confluence_username, settings.confluence_token,
                   settings.confluence_verify_ssl)

    # ------------------------------------------------------------ HTTP

    def _get(self, url, params=None, stream=False):
        for attempt in range(RETRIES):
            try:
                response = self.session.get(url, params=params, timeout=60, stream=stream)
            except requests.exceptions.SSLError as error:
                raise ConfluenceError(
                    "SSL certificate error. Inside the organization, set CONFLUENCE_VERIFY_SSL to the path "
                    f"of the organization's CA certificate file. ({error})"
                ) from error
            except requests.exceptions.RequestException as error:
                if attempt == RETRIES - 1:
                    raise ConfluenceError(f"Can't reach {self.base_url}: {error}") from error
                time.sleep(2 ** attempt)
                continue
            if response.status_code == 429 or response.status_code >= 500:
                if attempt == RETRIES - 1:
                    break
                time.sleep(float(response.headers.get("Retry-After", 2 ** attempt)))
                continue
            if response.status_code == 401:
                raise ConfluenceError(
                    "Confluence rejected the credentials (401). Cloud: CONFLUENCE_USERNAME is your e-mail and "
                    "CONFLUENCE_TOKEN an API token. Server/Data Center: leave CONFLUENCE_USERNAME empty and use "
                    "a personal access token."
                )
            if response.status_code == 403:
                raise ConfluenceError("No permission for this content (403).")
            if response.status_code == 404:
                raise ConfluenceError(f"Not found (404): {url}")
            response.raise_for_status()
            return response
        raise ConfluenceError(f"Confluence keeps failing ({response.status_code}) for {url}")

    def _search(self, cql, expand):
        """All results of a CQL content search, following the pagination links."""
        url, params = f"{self.api}/content/search", {"cql": cql, "expand": expand, "limit": PAGE_SIZE}
        while url:
            data = self._get(url, params).json()
            yield from data.get("results", [])
            next_link = data.get("_links", {}).get("next")
            if not next_link:
                return
            # The link is relative to the site (Server) or to the /wiki base (Cloud) and carries all parameters.
            url, params = self._absolute(next_link, data.get("_links", {}).get("base")), None

    def _absolute(self, link, base=None):
        if link.startswith("http"):
            return link
        base = (base or self.base_url).rstrip("/")
        if link.startswith(urlparse(base).path + "/") and urlparse(base).path:
            return f"{urlparse(base).scheme}://{urlparse(base).netloc}{link}"
        return base + link

    # ------------------------------------------------------------ content

    def check(self):
        """Raises ConfluenceError if the site can't be reached or the token is rejected."""
        self._get(f"{self.api}/space", {"limit": 1})

    def list_pages(self, source):
        kind, value = parse_source(source)
        if kind == "space":
            cql = f'space = "{value}" and type = page'
        else:
            cql = f"(id = {value} or ancestor = {value}) and type = page"
        pages = []
        for item in self._search(cql, "version,space"):
            pages.append(Page(
                id=str(item["id"]),
                title=item["title"],
                version=int(item.get("version", {}).get("number", 0)),
                space=item.get("space", {}).get("key", value if kind == "space" else ""),
                url=self._absolute(item.get("_links", {}).get("webui", "")),
            ))
        if not pages:
            raise ConfluenceError(f"No pages found for {source} (wrong key/URL, or no permission).")
        return pages

    def page_bodies(self, page_ids):
        """Page id -> rendered HTML of the page."""
        bodies = {}
        for start in range(0, len(page_ids), PAGE_SIZE):
            batch = page_ids[start : start + PAGE_SIZE]
            for item in self._search(f"id in ({','.join(batch)})", "body.view"):
                bodies[str(item["id"])] = item.get("body", {}).get("view", {}).get("value", "")
        return bodies

    def download(self, src):
        """
        An image on the Confluence site (attachments, diagrams). Images on
        other hosts are not fetched: the credentials must not leave the site.
        """
        url = urljoin(self.base_url + "/", src)
        if urlparse(url).netloc != self.host or "/images/icons/" in url or "emoticon" in url:
            return None
        response = self._get(url, stream=True)
        data = response.raw.read(MAX_IMAGE_BYTES + 1, decode_content=True)
        return None if len(data) > MAX_IMAGE_BYTES else data


def page_markdown(client, page, html):
    """A page's HTML as Markdown with image markers, and its images."""
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(html, "html.parser")
    for selector in (".toc-macro", ".confluence-information-macro-icon", "script", "style",
                     ".expand-control-icon", ".aui-icon"):
        for element in soup.select(selector):
            element.decompose()
    # The page title is the document's only top-level heading.
    for level in range(5, 0, -1):
        for heading in soup.find_all(f"h{level}"):
            heading.name = f"h{level + 1}"

    images = _Images()
    body = html_to_markdown(str(soup), images, resolve_image=client.download)
    return f"# {page.title}\n\n{body.strip()}\n", images.found


def configured(settings):
    return bool(settings.confluence_url and settings.confluence_token)


def sync(kb, client, sources, llm=None, progress=None):
    """
    Bring the knowledge base up to date with the given sources (space keys or
    page URLs). Pages that were synced from these sources before and are gone
    now are removed. Pages from sources not listed this time are left alone.
    """
    report = progress or (lambda message, fraction: None)
    result = SyncResult()
    sources = [s.strip() for s in sources if s.strip()]
    keys = [source_key(s) for s in sources]

    found = {}  # page id -> Page
    found_in = {}  # page id -> source keys
    for n, (source, key) in enumerate(zip(sources, keys)):
        report(f"Listing pages in {source}…", 0.05 * n / len(sources))
        for page in client.list_pages(source):
            found[page.id] = page
            found_in.setdefault(page.id, set()).add(key)

    registry = {d["doc_id"]: d for d in kb.documents() if d.get("source") == "confluence"}

    # Removed pages, and pages whose list of sources changed.
    for doc_id, entry in registry.items():
        others = [k for k in entry.get("confluence_sources", []) if k not in keys]
        page_sources = sorted(set(others) | found_in.get(entry["page_id"], set()))
        if not page_sources:
            kb.delete(doc_id)
            result.removed.append(entry["title"])
        elif page_sources != entry.get("confluence_sources"):
            kb.update_entry(doc_id, confluence_sources=page_sources)

    to_index = [p for p in found.values()
                if doc_id_for(p.id) not in registry or registry[doc_id_for(p.id)].get("version") != p.version]
    result.unchanged = len(found) - len(to_index)
    bodies = client.page_bodies([p.id for p in to_index]) if to_index else {}

    for n, page in enumerate(to_index):
        base, share = 0.05 + 0.95 * n / len(to_index), 0.95 / len(to_index)

        def page_progress(message, fraction, page=page, base=base, share=share):
            report(f"{page.title}: {message}", base + share * fraction)

        try:
            markdown, images = page_markdown(client, page, bodies.get(page.id, ""))
            if markdown.strip() == f"# {page.title}":
                result.empty += 1
                if doc_id_for(page.id) in registry:  # its content was removed
                    kb.delete(doc_id_for(page.id))
                continue
            entry = {
                "source": "confluence",
                "filename": f"Confluence · {page.space}" if page.space else "Confluence",
                "page_id": page.id,
                "version": page.version,
                "space": page.space,
                "url": page.url,
                "confluence_sources": sorted(found_in[page.id]),
            }
            is_update = doc_id_for(page.id) in registry
            kb.upsert_markdown(doc_id_for(page.id), markdown, images, entry, llm=llm, progress=page_progress)
            (result.updated if is_update else result.added).append(page.title)
        except Exception as error:  # one bad page doesn't stop the sync
            result.failed.append((page.title, str(error)))
    report("Done", 1.0)
    return result
