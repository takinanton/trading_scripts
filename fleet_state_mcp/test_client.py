""
import asyncio
import json
import os

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

HERE = os.path.dirname(os.path.abspath(__file__))
VENV_PY = os.path.join(HERE, ".venv", "bin", "python")
SERVER = os.path.join(HERE, "server.py")

async def main():
    params = StdioServerParameters(command=VENV_PY, args=[SERVER])
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            tools = await session.list_tools()
            print("TOOLS:", [t.name for t in tools.tools])

            print("\n=== fleet_equity ===")
            r = await session.call_tool("fleet_equity", {"hours": 1.0})
            eq = json.loads(r.content[0].text)
            print("fleet_equity_usd:", eq.get("fleet_equity_usd"),
                  "fleet_upnl_usd:", eq.get("fleet_upnl_usd"), "n_bots:", eq.get("n_bots"))
            for b in eq.get("bots", []):
                print(f"  {b['bot']:<22} {str(b['exchange']):<12} eq={b['equity_usd']} mm%={b['mm_pct']} upnl={b['upnl_usd']}")

            print("\n=== fleet_positions (n only) ===")
            r = await session.call_tool("fleet_positions", {"hours": 1.0})
            pos = json.loads(r.content[0].text)
            print("n_positions:", pos.get("n_positions"), "naked:", pos.get("NAKED_NO_SL"))
            seen = {}
            for p in pos.get("positions", []):
                seen.setdefault(p["bot"], 0)
                seen[p["bot"]] += 1
            print("per-bot:", seen)

            print("\n=== fleet_snapshot venue=nado ===")
            r = await session.call_tool("fleet_snapshot", {"venue": "nado"})
            snap = json.loads(r.content[0].text)
            print(json.dumps(snap, default=str, indent=1)[:900])

if __name__ == "__main__":
    asyncio.run(main())
