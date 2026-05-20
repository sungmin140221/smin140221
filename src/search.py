"""Web Search Integration"""

import asyncio
from typing import List, Dict, Optional
import aiohttp
from datetime import datetime


class WebSearch:
    """Web search using Tavily API"""

    def __init__(self, api_key: str):
        self.api_key = api_key
        self.base_url = "https://api.tavily.com/search"
        self.cache: Dict[str, List[Dict]] = {}

    async def search(self, query: str, max_results: int = 5) -> List[Dict]:
        """Search the web

        Args:
            query: Search query
            max_results: Maximum number of results

        Returns:
            List of search results
        """
        # Check cache
        if query in self.cache:
            return self.cache[query]

        async with aiohttp.ClientSession() as session:
            payload = {
                "api_key": self.api_key,
                "query": query,
                "max_results": max_results,
                "include_answer": True,
            }

            async with session.post(self.base_url, json=payload) as response:
                if response.status == 200:
                    data = await response.json()
                    results = data.get("results", [])
                    self.cache[query] = results
                    return results
                else:
                    return []

    async def search_news(self, query: str, max_results: int = 5) -> List[Dict]:
        """Search for news"""
        async with aiohttp.ClientSession() as session:
            payload = {
                "api_key": self.api_key,
                "query": query,
                "max_results": max_results,
                "topic": "news",
            }

            async with session.post(self.base_url, json=payload) as response:
                if response.status == 200:
                    data = await response.json()
                    return data.get("results", [])
                else:
                    return []

    def clear_cache(self) -> None:
        """Clear search cache"""
        self.cache.clear()
