"""Persistent local Colab MCP diagnostic client; no credential logging.
Authors: Pham Minh Thong, Nguyen Le Tan Tien, Dao Quoc Tuan.
External sources: installed googlecolab/colab-mcp session/websocket APIs;
Python asyncio/json/webbrowser APIs. AI assistance: OpenAI Codex.
Run using the existing colab-mcp Python environment. Requires browser Accept.
Only explicit tool calls from stdin are forwarded; notebook is never reset.
"""
import asyncio
import json
import sys
import webbrowser
from colab_mcp.session import ColabProxyClient
from colab_mcp.websocket_server import ColabWebSocketServer


async def main():
    async with ColabWebSocketServer() as websocket:
        async with ColabProxyClient(websocket) as proxy:
            # Notebook tạm không phụ thuộc quyền Drive của notebook cũ.
            notebook = 'https://colab.research.google.com/notebooks/empty.ipynb?authuser=thongpham796%40gmail.com'
            webbrowser.open_new_tab(notebook + f'#mcpProxyToken={websocket.token}&mcpProxyPort={websocket.port}')
            print('WAITING_BROWSER_ACCEPT (60s); verify thongpham796@gmail.com', flush=True)
            await proxy.await_proxy_connection()
            if not proxy.is_connected():
                print('NOT_CONNECTED: no tool call was executed', flush=True)
                return
            client = proxy.proxy_mcp_client
            catalog = await client.list_tools()
            print(json.dumps({'tools': [x.model_dump(mode='json') for x in catalog]}), flush=True)
            names = {x.name for x in catalog}
            while True:
                line = await asyncio.to_thread(sys.stdin.readline)
                if not line or line.strip() == 'quit':
                    break
                try:
                    request = json.loads(line)
                    if request['tool'] not in names:
                        raise ValueError('Tool not in discovered catalog')
                    response = await client.call_tool(request['tool'], request.get('arguments', {}))
                    print(response.model_dump_json(), flush=True)
                except Exception as exc:
                    # Do not echo server exception messages that may contain auth URLs.
                    print(json.dumps({'error_type': type(exc).__name__}), flush=True)


if __name__ == '__main__':
    asyncio.run(main())
