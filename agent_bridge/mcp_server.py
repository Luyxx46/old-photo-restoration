# -*- coding: utf-8 -*-
"""
agent_bridge/mcp_server.py
==========================
零额外依赖的标准 MCP (Model Context Protocol, JSON-RPC 2.0 over stdio) 工具服务器。
将全部纯传统旧照片修复、诊断、伪影巡检与回滚工具暴露给任意 MCP 兼容客户端
（如 Dify / 扣子 / Claude Desktop / Cursor / 本地多智能体系统）。

启动方式：
  python agent_bridge/mcp_server.py
"""

from __future__ import annotations

import json
import os
import sys
from typing import Any, Dict

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from agent_bridge.tool_registry import MCP_TOOL_SCHEMAS, RestorationAgentSession

SESSIONS: Dict[str, RestorationAgentSession] = {}
WORK_ROOT = os.path.join(BASE_DIR, "results", "mcp_sessions")


def _mcp_tool_list():
    """构建标准 MCP tools/list 清单（增加 create_session 管理工具）。"""
    tools = [
        {
            "name": "create_restoration_session",
            "description": "初始化一个旧照片修复会话，返回 session_id 与初始 ckpt_0 指标。",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "image_path": {"type": "string", "description": "待修复旧照片绝对路径"},
                    "reference_path": {"type": "string", "description": "可选参考原图路径"},
                },
                "required": ["image_path"],
            },
        }
    ]
    for s in MCP_TOOL_SCHEMAS:
        props = dict(s["parameters"].get("properties", {}))
        props["session_id"] = {"type": "string", "description": "会话ID"}
        req = list(s["parameters"].get("required", []))
        if "session_id" not in req:
            req.append("session_id")
        tools.append({
            "name": s["name"],
            "description": s["description"],
            "inputSchema": {"type": "object", "properties": props, "required": req},
        })
    return tools


def handle_jsonrpc(req: Dict[str, Any]) -> Dict[str, Any]:
    rid = req.get("id")
    method = req.get("method", "")
    params = req.get("params") or {}

    if method == "initialize":
        return {
            "jsonrpc": "2.0",
            "id": rid,
            "result": {
                "protocolVersion": "2024-11-05",
                "serverInfo": {"name": "oldphoto-traditional-dip-mcp", "version": "3.0.0"},
                "capabilities": {"tools": {}},
            },
        }

    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": rid, "result": {"tools": _mcp_tool_list()}}

    if method == "tools/call":
        tname = params.get("name", "")
        args = dict(params.get("arguments") or {})
        try:
            if tname == "create_restoration_session":
                sess = RestorationAgentSession(
                    image_path=args["image_path"],
                    work_dir=WORK_ROOT,
                    reference_path=args.get("reference_path"),
                )
                SESSIONS[sess.session_id] = sess
                out = {
                    "status": "success",
                    "session_id": sess.session_id,
                    "initial_state": "ckpt_0",
                    "metrics": sess.checkpoint_meta["ckpt_0"]["metrics"],
                }
            else:
                sid = args.pop("session_id", "")
                if sid not in SESSIONS:
                    raise ValueError(f"无效 session_id: {sid}")
                out = SESSIONS[sid].invoke(tname, args)
            return {
                "jsonrpc": "2.0",
                "id": rid,
                "result": {"content": [{"type": "text", "text": json.dumps(out, ensure_ascii=False)}]},
            }
        except Exception as exc:
            return {
                "jsonrpc": "2.0",
                "id": rid,
                "error": {"code": -32000, "message": str(exc)},
            }

    return {"jsonrpc": "2.0", "id": rid, "result": {}}


def serve_stdio():
    for raw in sys.stdin:
        raw = raw.strip()
        if not raw:
            continue
        try:
            req = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if "id" not in req:
            continue
        resp = handle_jsonrpc(req)
        sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    serve_stdio()
