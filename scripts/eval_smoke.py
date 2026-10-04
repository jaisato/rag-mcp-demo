import json
import urllib.request

payload = {"tool":"doc_search","input":{"query":"funcionalidades RAG MCP", "k":3}}
req = urllib.request.Request("http://localhost:8000/tool.invoke", data=json.dumps(payload).encode(), headers={"Content-Type":"application/json"})
with urllib.request.urlopen(req) as r:
    data = json.loads(r.read())
items = data["result"]["output"]["items"]
assert len(items) >= 1, "sin resultados"
assert any(i.get("source") or i.get("cursor") for i in items), "sin cita/source/cursor"
print("OK", len(items), items[0].get("source"))
