"""Add site navigation and canonical URLs to all Pages output, including tutorials."""

import re
from pathlib import Path
from urllib.parse import quote
from xml.etree import ElementTree as ET


BASE_URL = "https://piyushsao.org/ghosts-of-softmax/"

NAV_STYLE = """<style id="portfolio-style">
html { scroll-padding-top: 4.5rem; }
.portfolio-nav {
  position: sticky;
  top: 0;
  z-index: 20;
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  gap: .25rem 1rem;
  padding: .65rem 0;
  margin: 0 auto 1.5rem;
  max-width: 68rem;
  background: var(--bg, var(--jp-layout-color0, white));
  color: var(--fg, var(--jp-ui-font-color1, #222));
  border-bottom: 1px solid var(--border, #ccc);
  font: 600 .85rem/1.5 system-ui, sans-serif;
}
.portfolio-nav a { color: var(--accent, #534ab7); text-decoration: underline; text-underline-offset: 3px; }
</style>
"""


def navigation(relative: str) -> str:
    companion = "<span>Ghosts of Softmax · Research companion</span>"
    if relative:
        companion = '<a href="/ghosts-of-softmax/">Ghosts of Softmax</a>'
    return f'''
<nav class="portfolio-nav" aria-label="Research site">
  <a href="https://piyushsao.org/publications/#sao2026ghosts">← Piyush K. Sao / Publications</a>
  {companion}
</nav>'''


def build(docs: Path) -> None:
    if not (docs / "index.html").is_file():
        raise ValueError(f"Missing homepage in {docs}")

    sitemap = ET.Element("urlset", xmlns="http://www.sitemaps.org/schemas/sitemap/0.9")
    for path in sorted(docs.rglob("*.html")):
        relative = path.relative_to(docs).as_posix()
        if path.name == "index.html":
            relative = relative.removesuffix("index.html")
        url = BASE_URL + quote(relative)

        # Keep notebook output, scripts and embedded figures byte-for-byte intact.
        markup = path.read_text(encoding="utf-8")
        tags = f'<link rel="canonical" href="{url}">\n<meta property="og:url" content="{url}">\n'
        head, closing, body = markup.partition("</head>")
        if not closing or "<head>" not in head:
            raise ValueError(f"Missing HTML head in {path}")
        head = head.removesuffix(tags).removesuffix(NAV_STYLE)
        if 'rel="canonical"' in head or 'property="og:url"' in head:
            raise ValueError(f"Conflicting canonical or og:url in {path}")
        # Preserve any attributes that nbconvert added to the opening body tag.
        opening = re.search(r"<body\b[^>]*>", body, re.IGNORECASE)
        if not opening:
            raise ValueError(f"Missing HTML body in {path}")
        nav = navigation(relative)
        prefix, content = body[:opening.end()], body[opening.end():]
        body = prefix + nav + content.removeprefix(nav)
        path.write_text(head + NAV_STYLE + tags + closing + body, encoding="utf-8")
        ET.SubElement(ET.SubElement(sitemap, "url"), "loc").text = url

    ET.indent(sitemap)
    ET.ElementTree(sitemap).write(docs / "sitemap.xml", encoding="utf-8", xml_declaration=True)


if __name__ == "__main__":
    build(Path(__file__).resolve().parents[1] / "docs")
