"""Exercise the installed stdio server from a real MCP client, without a network key."""

import asyncio
import sys

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


async def main() -> None:
    server = StdioServerParameters(
        command=sys.executable,
        args=["-m", "fw.cli", "mcp"],
        env={"OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"},
    )
    async with stdio_client(server) as (r, w), ClientSession(r, w) as session:
        await session.initialize()
        tools = await session.list_tools()
        print([t.name for t in tools.tools], flush=True)
        for name in ["get_status", "list_strategies", "list_instruments"]:
            reply = await session.call_tool(name, {})
            assert not reply.isError, name
        bad = await session.call_tool("list_instruments", {"name": "../demo"})
        assert bad.isError
        if "--cached" in sys.argv:
            for name in ["check_data_quality", "run_backtest", "get_report"]:
                reply = await session.call_tool(name, {})
                assert not reply.isError and reply.structuredContent, name
                if name == "run_backtest":
                    assert reply.structuredContent["ok"]
                if name == "get_report":
                    assert reply.structuredContent["unit"] == "gross_points"
                    print("Verified", reply.structuredContent["bars"], "bars")


if __name__ == "__main__":
    # A blocked server must fail the check instead of holding it for hours.
    asyncio.run(asyncio.wait_for(main(), timeout=300))
