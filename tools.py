"""Tools the Researcher agent can call: web search, page fetch, calculator, clock.

Everything returns a plain string and never raises: errors come back as text so the
model can react to them. Tool output is untrusted data (it may come from the web).
"""

import ast
import ipaddress
import json
import math
import operator
import re
import socket
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime
from html.parser import HTMLParser
from typing import Any, Callable, Dict
from zoneinfo import ZoneInfo

MAX_RESULT_CHARS = 3000
MAX_PAGE_BYTES = 300_000
MAX_REDIRECTS = 3
USER_AGENT = "zep-memory-assistant/3.0 (+local research tool)"


# ------------------------------------------------------------------ calculator
_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPS = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_FUNCS = {
    "sqrt": math.sqrt, "sin": math.sin, "cos": math.cos, "tan": math.tan,
    "log": math.log, "log10": math.log10, "exp": math.exp, "abs": abs,
    "round": round, "floor": math.floor, "ceil": math.ceil,
}
_CONSTS = {"pi": math.pi, "e": math.e}


def _eval(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _eval(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) \
            and not isinstance(node.value, bool):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
        left, right = _eval(node.left), _eval(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 1000:
            raise ValueError("exponent too large")
        return _BIN_OPS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return _UNARY_OPS[type(node.op)](_eval(node.operand))
    if isinstance(node, ast.Name) and node.id in _CONSTS:
        return _CONSTS[node.id]
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) \
            and node.func.id in _FUNCS and not node.keywords:
        return _FUNCS[node.func.id](*[_eval(a) for a in node.args])
    raise ValueError("unsupported expression")


def calculator(expression: str) -> str:
    """Evaluate arithmetic like '(12.5 * 4) / 3' or 'sqrt(2) ** 3'."""
    expression = (expression or "").strip().replace("^", "**")
    if not expression or len(expression) > 200:
        return "Error: give an arithmetic expression up to 200 characters."
    try:
        result = _eval(ast.parse(expression, mode="eval"))
    except ZeroDivisionError:
        return "Error: division by zero."
    except Exception as e:
        return f"Error: could not evaluate ({e})."
    if isinstance(result, float) and result.is_integer() and abs(result) < 1e15:
        result = int(result)
    return str(result)


# ------------------------------------------------------------------- current time
def current_time(timezone: str = "UTC") -> str:
    """Current date and time in an IANA timezone, e.g. 'Asia/Kolkata'."""
    try:
        now = datetime.now(ZoneInfo(timezone or "UTC"))
    except Exception:
        return f"Error: unknown timezone '{timezone}'. Use names like 'Asia/Kolkata' or 'UTC'."
    return now.strftime("%A, %d %B %Y, %H:%M:%S %Z (UTC%z)")


# ------------------------------------------------------------- safe web access
def _check_public_url(url: str) -> str:
    """Return the url if it is http(s) and points to a public host, else raise ValueError."""
    parts = urllib.parse.urlsplit(url)
    if parts.scheme not in ("http", "https"):
        raise ValueError("only http and https URLs are allowed")
    host = parts.hostname
    if not host:
        raise ValueError("URL has no host")
    try:
        infos = socket.getaddrinfo(host, parts.port or (443 if parts.scheme == "https" else 80))
    except socket.gaierror:
        raise ValueError(f"could not resolve host '{host}'") from None
    for info in infos:
        if not ipaddress.ip_address(info[4][0]).is_global:
            raise ValueError("this address is not a public website")
    return url


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):  # we follow redirects ourselves, with checks
        return None


class _TextExtractor(HTMLParser):
    _SKIP = {"script", "style", "noscript", "svg", "head"}

    def __init__(self):
        super().__init__()
        self._skip_depth = 0
        self.parts: list[str] = []

    def handle_starttag(self, tag, attrs):
        if tag in self._SKIP:
            self._skip_depth += 1
        elif tag in ("p", "br", "div", "li", "h1", "h2", "h3", "tr"):
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag in self._SKIP and self._skip_depth:
            self._skip_depth -= 1

    def handle_data(self, data):
        if not self._skip_depth:
            self.parts.append(data)


def html_to_text(html: str) -> str:
    parser = _TextExtractor()
    parser.feed(html)
    text = "".join(parser.parts)
    text = re.sub(r"[ \t\r\f\v]+", " ", text)
    return re.sub(r"\n\s*\n+", "\n\n", text).strip()


def fetch_url(url: str) -> str:
    """Download a public web page and return its readable text."""
    opener = urllib.request.build_opener(_NoRedirect)
    current = (url or "").strip()
    try:
        for _ in range(MAX_REDIRECTS + 1):
            _check_public_url(current)
            request = urllib.request.Request(current, headers={"User-Agent": USER_AGENT})
            try:
                response = opener.open(request, timeout=10)
            except urllib.error.HTTPError as e:
                if e.code in (301, 302, 303, 307, 308) and e.headers.get("Location"):
                    current = urllib.parse.urljoin(current, e.headers["Location"])
                    continue
                return f"Error: the site answered HTTP {e.code}."
            with response:
                ctype = response.headers.get_content_type()
                if ctype not in ("text/html", "text/plain", "application/xhtml+xml"):
                    return f"Error: unsupported content type '{ctype}'."
                raw = response.read(MAX_PAGE_BYTES)
                charset = response.headers.get_content_charset() or "utf-8"
            text = raw.decode(charset, errors="replace")
            return html_to_text(text) if ctype != "text/plain" else text.strip()
        return "Error: too many redirects."
    except ValueError as e:
        return f"Error: {e}."
    except Exception as e:
        return f"Error: could not fetch the page ({type(e).__name__}: {e})."


def _wikipedia_search(query: str, limit: int) -> str:
    params = urllib.parse.urlencode(
        {"action": "query", "list": "search", "srsearch": query,
         "srlimit": limit, "format": "json"}
    )
    url = f"https://en.wikipedia.org/w/api.php?{params}"
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=10) as response:
        data = json.loads(response.read(MAX_PAGE_BYTES))
    hits = data.get("query", {}).get("search", [])
    lines = []
    for hit in hits:
        title = hit["title"]
        snippet = re.sub(r"<[^>]+>", "", hit.get("snippet", ""))
        page = "https://en.wikipedia.org/wiki/" + urllib.parse.quote(title.replace(" ", "_"))
        lines.append(f"- {title}: {snippet}\n  {page}")
    return "\n".join(lines)


def web_search(query: str, max_results: int = 5) -> str:
    """Search the web (DuckDuckGo, with Wikipedia as a fallback)."""
    query = (query or "").strip()
    if not query:
        return "Error: empty search query."
    limit = max(1, min(int(max_results or 5), 8))

    try:
        from ddgs import DDGS

        results = DDGS().text(query, max_results=limit) or []
        if results:
            return "\n".join(
                f"- {r.get('title', '')}: {r.get('body', '')}\n  {r.get('href', '')}"
                for r in results
            )
    except Exception:
        pass  # fall through to Wikipedia

    try:
        text = _wikipedia_search(query, limit)
        if text:
            return "(Fallback source: Wikipedia)\n" + text
    except Exception as e:
        return f"Error: search failed ({type(e).__name__}: {e})."
    return "No results found."


# ---------------------------------------------------------------------- registry
def _schema(name: str, description: str, properties: dict, required: list) -> dict:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {"type": "object", "properties": properties, "required": required},
        },
    }


TOOLS: Dict[str, Dict[str, Any]] = {
    "web_search": {
        "fn": web_search,
        "schema": _schema(
            "web_search",
            "Search the web for current information, news, facts. Returns titles, snippets, URLs.",
            {"query": {"type": "string", "description": "What to search for"}},
            ["query"],
        ),
    },
    "fetch_url": {
        "fn": fetch_url,
        "schema": _schema(
            "fetch_url",
            "Open a public web page (http/https) and read its text. Use after web_search.",
            {"url": {"type": "string", "description": "Full URL of the page"}},
            ["url"],
        ),
    },
    "calculator": {
        "fn": calculator,
        "schema": _schema(
            "calculator",
            "Evaluate an arithmetic expression exactly. Supports + - * / // % ** sqrt sin cos "
            "log exp pi e.",
            {"expression": {"type": "string", "description": "e.g. (12.5*4)/3"}},
            ["expression"],
        ),
    },
    "current_time": {
        "fn": current_time,
        "schema": _schema(
            "current_time",
            "Get the current date and time in a timezone.",
            {"timezone": {"type": "string", "description": "IANA name, e.g. Asia/Kolkata"}},
            [],
        ),
    },
}


def tool_schemas() -> list:
    return [t["schema"] for t in TOOLS.values()]


def run_tool(name: str, arguments: Any) -> str:
    """Run a tool by name. Never raises; the result is truncated for the model."""
    tool = TOOLS.get(name)
    if tool is None:
        return f"Error: unknown tool '{name}'. Available: {', '.join(TOOLS)}."
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments or "{}")
        except json.JSONDecodeError:
            return "Error: tool arguments were not valid JSON."
    if not isinstance(arguments, dict):
        return "Error: tool arguments must be an object."
    allowed = tool["schema"]["function"]["parameters"]["properties"]
    kwargs = {k: v for k, v in arguments.items() if k in allowed}
    try:
        result = str(tool["fn"](**kwargs))
    except TypeError as e:
        return f"Error: bad arguments for {name} ({e})."
    except Exception as e:
        return f"Error: {name} failed ({type(e).__name__}: {e})."
    if len(result) > MAX_RESULT_CHARS:
        result = result[:MAX_RESULT_CHARS] + "\n...[truncated]"
    return result
