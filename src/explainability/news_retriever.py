"""
File: src/explainability/news_retriever.py
Role: Real-Time External Context Engine
Description: Queries the Tavily Search API for real-time localized disruptions (weather,
monsoon flooding, transport strikes, supply shocks) targeting specific APMC mandi clusters.
Returns an empty list on missing credentials or timeouts instead of fake error snippets.
Dependencies: tavily-python, python-dotenv
"""

import os
from dotenv import load_dotenv
from tavily import TavilyClient

load_dotenv()


class NewsRetriever:
    def __init__(self, api_key=None):
        self.api_key = api_key or os.environ.get("TAVILY_API_KEY")
        self.client = TavilyClient(api_key=self.api_key) if self.api_key else None

    @staticmethod
    def _clean_mandi_label(name: str) -> str:
        """Strips canonical district/state suffix and redundant 'Apmc' tokens for clean search."""
        short = str(name).split(" | ")[0].strip()
        return short.replace(" Apmc", "").replace(" APMC", "").strip()

    def search_disruptions(
        self,
        target_mandi: str,
        neighbor_mandis=None,
        commodity: str = "Tomato",
        query_context: str = "weather flood harvest arrival",
    ):
        """Returns verified news snippets or [] when API key is missing/unreachable."""
        if not self.client:
            return []

        cluster_names = [self._clean_mandi_label(target_mandi)]
        if neighbor_mandis:
            for nbr in neighbor_mandis[:2]:
                lbl = self._clean_mandi_label(nbr.get("mandi", ""))
                if lbl and lbl not in cluster_names:
                    cluster_names.append(lbl)

        cluster_str = " OR ".join(cluster_names)
        query = f"({cluster_str}) {commodity} mandi APMC {query_context}"

        try:
            response = self.client.search(
                query=query,
                search_depth="advanced",
                max_results=3,
                include_raw_content=False,
                timeout=10,
            )
            return [
                {
                    "title": item.get("title", ""),
                    "content": item.get("content", ""),
                    "url": item.get("url", ""),
                }
                for item in response.get("results", [])
                if item.get("content")
            ]
        except Exception as exc:
            print(f"Warning: Tavily search failed ({exc}); proceeding without external news context.")
            return []
