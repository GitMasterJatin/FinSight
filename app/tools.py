"""Tool definitions and executors for the agent.

Each tool is defined with a JSON schema (sent to Claude) and a Python
executor. Descriptions state *when* to call the tool, not just what it does —
that's what drives correct tool selection.
"""

import json

import yfinance as yf

from app import rag

TOOLS = [
    {
        "name": "search_documents",
        "description": (
            "Semantic search over the user's uploaded financial documents "
            "(annual reports, earnings releases, filings). Call this whenever the "
            "question could be answered by an uploaded document — revenue figures, "
            "risk factors, management commentary, segment data. Returns matching "
            "passages with document name and page number for citation."
        ),
        "strict": True,
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Natural-language search query, e.g. 'revenue growth by segment 2025'",
                },
                "doc_name": {
                    "type": ["string", "null"],
                    "description": "Restrict search to one document by exact name. Null searches all documents.",
                },
            },
            "required": ["query", "doc_name"],
            "additionalProperties": False,
        },
    },
    {
        "name": "list_documents",
        "description": (
            "List the documents the user has uploaded and indexed. Call this first "
            "when you're unsure what documents are available or how one is named."
        ),
        "strict": True,
        "input_schema": {
            "type": "object",
            "properties": {},
            "required": [],
            "additionalProperties": False,
        },
    },
    {
        "name": "get_stock_data",
        "description": (
            "Fetch live market data for a stock ticker: current price, market cap, "
            "P/E ratio, 52-week range, and recent price history. Call this when the "
            "user asks about current prices, valuation, or wants document figures "
            "compared against the market. Use the exchange ticker symbol "
            "(e.g. 'AAPL', 'AXP', 'RELIANCE.NS' for NSE-listed Indian stocks)."
        ),
        "strict": True,
        "input_schema": {
            "type": "object",
            "properties": {
                "ticker": {
                    "type": "string",
                    "description": "Exchange ticker symbol, e.g. 'AAPL' or 'TCS.NS'",
                },
                "history_period": {
                    "type": "string",
                    "enum": ["1mo", "3mo", "6mo", "1y"],
                    "description": "How much price history to include",
                },
            },
            "required": ["ticker", "history_period"],
            "additionalProperties": False,
        },
    },
]


def _get_stock_data(ticker: str, history_period: str) -> dict:
    t = yf.Ticker(ticker)
    info = t.info
    if not info or info.get("regularMarketPrice") is None and info.get("currentPrice") is None:
        raise ValueError(f"No market data found for ticker '{ticker}'. Check the symbol.")

    hist = t.history(period=history_period)
    # weekly closes keep the payload small enough for the model
    closes = hist["Close"].resample("W").last().dropna()
    history = {str(d.date()): round(v, 2) for d, v in closes.items()}

    return {
        "ticker": ticker,
        "name": info.get("longName"),
        "currency": info.get("currency"),
        "current_price": info.get("currentPrice") or info.get("regularMarketPrice"),
        "market_cap": info.get("marketCap"),
        "trailing_pe": info.get("trailingPE"),
        "forward_pe": info.get("forwardPE"),
        "52_week_low": info.get("fiftyTwoWeekLow"),
        "52_week_high": info.get("fiftyTwoWeekHigh"),
        "dividend_yield": info.get("dividendYield"),
        "weekly_closes": history,
    }


def execute_tool(name: str, tool_input: dict) -> tuple[str, bool]:
    """Run a tool and return (result_json, is_error)."""
    try:
        if name == "search_documents":
            result = rag.search(tool_input["query"], tool_input.get("doc_name"))
            if not result:
                return json.dumps({"results": [], "note": "No matching passages. Try list_documents to see what's indexed."}), False
            return json.dumps({"results": result}), False
        if name == "list_documents":
            return json.dumps({"documents": rag.list_documents()}), False
        if name == "get_stock_data":
            return json.dumps(_get_stock_data(tool_input["ticker"], tool_input["history_period"])), False
        return f"Unknown tool: {name}", True
    except Exception as e:
        return f"Tool error: {e}", True
