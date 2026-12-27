"""MCP-style tool server over stdio (JSON-RPC 2.0): tools/list + tools/call.
Tools: search_docs, get_schema, run_sql, ask_copilot.
Run: python -m app.mcp_server   (then send one JSON object per line)
Example: {"jsonrpc":"2.0","id":1,"method":"tools/list"}
"""
import json, sys
from .graph import ask, get_index
from .sql_engine import schema_text, execute_sql

TOOLS = [
 {"name": "search_docs", "description": "Hybrid RAG search over finance documents",
  "inputSchema": {"type": "object", "properties": {"query": {"type": "string"},
                  "top_k": {"type": "integer", "default": 5}}, "required": ["query"]}},
 {"name": "get_schema", "description": "Relational schema + data dictionary",
  "inputSchema": {"type": "object", "properties": {}}},
 {"name": "run_sql", "description": "Execute ONE read-only SELECT (validated, allowlisted)",
  "inputSchema": {"type": "object", "properties": {"sql": {"type": "string"}}, "required": ["sql"]}},
 {"name": "ask_copilot", "description": "Full agent: router + RAG + Text-to-SQL + grounded answer",
  "inputSchema": {"type": "object", "properties": {"question": {"type": "string"}}, "required": ["question"]}},
]

def call_tool(name, args):
    if name == "search_docs":
        return get_index().search(args["query"], top_k=int(args.get("top_k", 5)))
    if name == "get_schema": return {"schema": schema_text()}
    if name == "run_sql": return execute_sql(args["sql"])
    if name == "ask_copilot": return ask(args["question"])
    raise ValueError(f"unknown tool {name}")

def handle(msg):
    method, mid = msg.get("method"), msg.get("id")
    try:
        if method == "tools/list": result = {"tools": TOOLS}
        elif method == "tools/call":
            p = msg.get("params", {})
            result = {"content": [{"type": "text",
                        "text": json.dumps(call_tool(p["name"], p.get("arguments", {})),
                                           default=str)}]}
        elif method == "initialize":
            result = {"protocolVersion": "2024-11-05",
                      "serverInfo": {"name": "multihybrid-copilot", "version": "1.0.0"},
                      "capabilities": {"tools": {}}}
        else:
            return {"jsonrpc": "2.0", "id": mid,
                    "error": {"code": -32601, "message": f"method not found: {method}"}}
        return {"jsonrpc": "2.0", "id": mid, "result": result}
    except Exception as e:
        return {"jsonrpc": "2.0", "id": mid, "error": {"code": -32000, "message": str(e)}}

def main():
    for line in sys.stdin:
        if line.strip():
            print(json.dumps(handle(json.loads(line)), default=str), flush=True)

if __name__ == "__main__":
    main()
