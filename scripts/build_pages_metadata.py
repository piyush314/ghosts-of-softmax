"""Set URLs on the complete Pages artifact, including nbconvert tutorials."""

from pathlib import Path
from urllib.parse import quote
from xml.etree import ElementTree as ET


BASE_URL = "https://piyushsao.org/ghosts-of-softmax/"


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
        head = head.removesuffix(tags)
        if 'rel="canonical"' in head or 'property="og:url"' in head:
            raise ValueError(f"Conflicting canonical or og:url in {path}")
        path.write_text(head + tags + closing + body, encoding="utf-8")
        ET.SubElement(ET.SubElement(sitemap, "url"), "loc").text = url

    ET.indent(sitemap)
    ET.ElementTree(sitemap).write(docs / "sitemap.xml", encoding="utf-8", xml_declaration=True)


if __name__ == "__main__":
    build(Path(__file__).resolve().parents[1] / "docs")
