"""
Offline tests for the NCBI response parsing.

These do NOT hit the network. They feed realistic E-utilities payloads through
the parsing code by monkeypatching ``ncbi._get``, verifying the fragile XML/JSON
handling. Run with:  python -m pytest tests/  (or) python tests/test_parsing.py
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agent import ncbi  # noqa: E402


class FakeResp:
    def __init__(self, *, json_data=None, text_data=""):
        self._json = json_data
        self.text = text_data

    def json(self):
        return self._json


def patch_get(mapping):
    """Patch ncbi._get to dispatch on endpoint name."""
    def fake_get(endpoint, params, timeout=30):
        for key, resp in mapping.items():
            if key in endpoint:
                return resp
        raise AssertionError(f"unexpected endpoint {endpoint}")
    ncbi._get = fake_get  # type: ignore[assignment]


PUBMED_XML = """<?xml version="1.0"?>
<PubmedArticleSet>
 <PubmedArticle>
  <MedlineCitation>
   <PMID>12345678</PMID>
   <Article>
    <Journal><Title>New England Journal of Medicine</Title>
     <JournalIssue><PubDate><Year>2023</Year></PubDate></JournalIssue>
    </Journal>
    <ArticleTitle>Metformin and cardiovascular outcomes in type 2 diabetes</ArticleTitle>
    <Abstract>
     <AbstractText Label="BACKGROUND">Metformin is first-line therapy.</AbstractText>
     <AbstractText Label="RESULTS">Reduced MACE by 20%.</AbstractText>
    </Abstract>
    <AuthorList>
     <Author><LastName>Smith</LastName><Initials>JA</Initials></Author>
     <Author><LastName>Doe</LastName><Initials>R</Initials></Author>
    </AuthorList>
   </Article>
  </MedlineCitation>
 </PubmedArticle>
</PubmedArticleSet>"""

PMC_XML = """<?xml version="1.0"?>
<pmc-articleset>
 <article>
  <front>
   <journal-meta><journal-title-group><journal-title>PLOS ONE</journal-title></journal-title-group></journal-meta>
   <article-meta>
    <article-id pub-id-type="pmc">7654321</article-id>
    <title-group><article-title>Early goal-directed therapy in sepsis</article-title></title-group>
    <contrib-group>
     <contrib contrib-type="author"><name><surname>Nguyen</surname><given-names>T</given-names></name></contrib>
    </contrib-group>
    <pub-date><year>2022</year></pub-date>
   </article-meta>
  </front>
  <body>
   <sec><title>Introduction</title><p>Sepsis is a leading cause of mortality.</p></sec>
   <sec><title>Methods</title><p>We enrolled 500 patients.</p></sec>
  </body>
 </article>
</pmc-articleset>"""

BOOKS_SUMMARY = {
    "result": {
        "uids": ["55555"],
        "55555": {
            "uid": "55555",
            "title": "Community-Acquired Pneumonia",
            "book": "StatPearls",
            "pubdate": "2024",
            "excerpt": "Community-acquired pneumonia is an infection of the lung parenchyma.",
            "articleids": [{"idtype": "bookaccession", "value": "NBK430749"}],
        },
    }
}


def test_pubmed():
    patch_get({"efetch": FakeResp(text_data=PUBMED_XML)})
    arts = ncbi.fetch_pubmed_abstracts(["12345678"])
    assert len(arts) == 1
    a = arts[0]
    assert a.uid == "12345678"
    assert "Metformin" in a.title
    assert a.source == "New England Journal of Medicine"
    assert a.pubdate == "2023"
    assert a.authors == ["Smith JA", "Doe R"]
    assert "BACKGROUND: Metformin is first-line" in a.abstract
    assert "RESULTS: Reduced MACE" in a.abstract
    assert a.url == "https://pubmed.ncbi.nlm.nih.gov/12345678/"
    print("PubMed parse OK ->", a.title)


def test_pmc():
    patch_get({"efetch": FakeResp(text_data=PMC_XML)})
    arts = ncbi.fetch_pmc_fulltext(["PMC7654321"])
    assert len(arts) == 1
    a = arts[0]
    assert a.uid == "7654321"
    assert a.source == "PLOS ONE"
    assert a.authors == ["Nguyen T"]
    assert "leading cause of mortality" in a.abstract
    assert "500 patients" in a.abstract
    assert a.url == "https://www.ncbi.nlm.nih.gov/pmc/articles/PMC7654321/"
    print("PMC parse OK ->", a.title)


def test_statpearls():
    patch_get({"esummary": FakeResp(json_data=BOOKS_SUMMARY)})
    arts = ncbi.fetch_book_excerpts(["55555"])
    assert len(arts) == 1
    a = arts[0]
    assert a.title == "Community-Acquired Pneumonia"
    assert a.source == "StatPearls"
    assert "lung parenchyma" in a.abstract
    assert a.url == "https://www.ncbi.nlm.nih.gov/books/NBK430749/"
    print("StatPearls parse OK ->", a.title)


def test_markdown_render():
    a = ncbi.Article(
        uid="1", title="T", source="J", pubdate="2024",
        authors=["A B", "C D"], abstract="Body.", url="http://x",
    )
    md = a.to_markdown()
    assert "**T**" in md and "Body." in md and "http://x" in md
    print("Markdown render OK")


if __name__ == "__main__":
    test_pubmed()
    test_pmc()
    test_statpearls()
    test_markdown_render()
    print("\nAll offline parsing tests passed.")
