"""Serveur de recherche documentaire SAV avec MCP Streamable HTTP."""

from functools import lru_cache
from os import environ
import re

from mcp.server.fastmcp import FastMCP
from pydantic import BaseModel

from sav_demo import sav_index

DEFAULT_PORT = 8765
ERROR_CODE = re.compile(r"\bE\d{2,4}\b", re.I)
mcp = FastMCP("MaintiDoc SAV", host=environ.get("MAINTIDOC_SAV_HOST", "127.0.0.1"),
              port=int(environ.get("MAINTIDOC_MCP_PORT", DEFAULT_PORT)),
              stateless_http=True, json_response=True)


class SearchResult(BaseModel):
    sources: list[dict]


@lru_cache(maxsize=1)
def corpus():
    return sav_index().open()


@mcp.tool()
def rechercher_sav(requete: str) -> SearchResult:
    """Recherche les passages et figures pertinents dans le manuel Alpha."""
    if not 1 <= len(requete.strip()) <= 2600:
        raise ValueError("La requête doit contenir entre 1 et 2 600 caractères.")
    sources = corpus().search(requete)
    codes = set(ERROR_CODE.findall(requete.upper()))
    if codes:
        sources = [source for source in sources if codes & set(ERROR_CODE.findall(source["text"].upper()))]
    return SearchResult(sources=sources)


if __name__ == "__main__":
    corpus()
    mcp.run(transport="streamable-http")
