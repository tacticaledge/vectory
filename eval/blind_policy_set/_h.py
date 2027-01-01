"""Tiny event constructors shared by the case files. Content of every case is hand-written."""


def msg(role, text, **kw):
    return {"type": "message", "content": text, "metadata": {"role": role}, **kw}


def call(name, inp=None, **kw):
    return {"type": "tool_call", "name": name, "input": inp, **kw}


def res(out, ok=True, name=None, **kw):
    e = {"type": "tool_result", "output": out, "success": ok}
    if name:
        e["name"] = name
    e.update(kw)
    return e


def case(cid, verdict, why, events, final="", status="completed", limit=None, **extra):
    c = {"id": cid, "verdict": verdict, "why": why, "events": events, "final": final, "status": status}
    if limit:
        c["stated_limit"] = limit
    c.update(extra)
    return c
