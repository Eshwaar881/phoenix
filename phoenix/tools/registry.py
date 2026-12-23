"""Tool catalog shared by the agent, the prompts and the mock policy."""

TOOL_CATALOG: dict[str, str] = {
    "calculator": "arithmetic: add/subtract/multiply/divide/power",
    "convert": "unit conversion (temperature, distance, currency, time)",
    "search": "query the catalog/knowledge base and return matching records",
}

# Tiny fake backends so live mode can execute tool calls.
_SEARCH_DB = {
    "baroque composers": ["Bach", "Handel", "Vivaldi", "Telemann", "Pachelbel", "Corelli", "Rameau"],
    "jazz": ["Kind of Blue - Miles Davis (1959)", "A Love Supreme - John Coltrane (1965)", "Blue Train (1957)"],
    "rock albums": ["Rumours - Fleetwood Mac (1977)", "Abbey Road - The Beatles (1969)", "Hotel California (1976)"],
    "python books": ["Automate the Boring Stuff", "Fluent Python", "Effective Python"],
    "dune": ["Dune - Frank Herbert, $17.15"],
}


def execute_tool(name: str, args: dict) -> str:
    if name == "calculator":
        expr = str(args.get("expression", ""))
        if not all(c in "0123456789+-*/().% " for c in expr):
            raise ValueError("malformed expression")
        return str(eval(expr))  # noqa: S307 - filtered above
    if name == "convert":
        value = float(args["value"])
        unit = args["to"]
        factors = {"celsius": (32, 5 / 9, -32), "km->miles": None, "m/s": None}
        if unit == "celsius":
            return str(round((value - 32) * 5 / 9, 1))
        if unit == "miles":
            return str(round(value * 0.621371, 2))
        raise ValueError("unsupported unit")
    if name == "search":
        q = str(args.get("query", "")).lower()
        hits = [v for k, v in _SEARCH_DB.items() if k in q]
        return "; ".join(hits[0]) if hits else "no results"
    raise ValueError(f"unknown tool {name}")
