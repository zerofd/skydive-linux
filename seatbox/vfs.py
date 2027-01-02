"""In-memory per-task scratchpad filesystem.

Allows the CUA model to keep structured notes, plans, extracted data, and scratch files
with list / read / write / append / search / patch operations without touching disk.
"""
from __future__ import annotations

import builtins
from dataclasses import dataclass, field


@dataclass
class TaskVFS:
    files: dict[str, str] = field(default_factory=dict)
    max_file_bytes: int = 256 * 1024

    def _norm(self, path: str) -> str:
        p = path.strip().lstrip("/")
        if not p or ".." in p.split("/"):
            raise ValueError(f"Invalid VFS path: {path!r}")
        return p

    def list(self, prefix: str = "") -> list[dict]:
        pref = prefix.strip().lstrip("/")
        out = []
        for k in sorted(self.files):
            if pref and not k.startswith(pref):
                continue
            v = self.files[k]
            out.append({"path": k, "bytes": len(v.encode("utf-8")), "lines": v.count("\n") + (1 if v else 0)})
        return out

    def write(self, path: str, content: str) -> dict:
        p = self._norm(path)
        if len(content.encode("utf-8")) > self.max_file_bytes:
            raise ValueError("VFS file exceeds max_file_bytes")
        self.files[p] = content
        return {"ok": True, "path": p, "bytes": len(content.encode("utf-8"))}

    def append(self, path: str, content: str) -> dict:
        p = self._norm(path)
        cur = self.files.get(p, "")
        nxt = cur + content
        if len(nxt.encode("utf-8")) > self.max_file_bytes:
            raise ValueError("VFS file exceeds max_file_bytes")
        self.files[p] = nxt
        return {"ok": True, "path": p, "bytes": len(nxt.encode("utf-8"))}

    def read(self, path: str, offset: int = 0, limit: int = 200) -> dict:
        p = self._norm(path)
        if p not in self.files:
            return {"ok": False, "error": f"not_found: {p}"}
        lines = self.files[p].splitlines()
        sl = lines[max(0, offset): max(0, offset) + max(1, limit)]
        return {
            "ok": True,
            "path": p,
            "total_lines": len(lines),
            "offset": offset,
            "content": "\n".join(sl),
        }

    def search(self, text: str, limit: int = 20) -> builtins.list[dict]:
        q = text.lower()
        hits = []
        for p in sorted(self.files):
            for idx, line in enumerate(self.files[p].splitlines(), 1):
                if q in line.lower():
                    hits.append({"path": p, "line": idx, "text": line[:200]})
                    if len(hits) >= limit:
                        return hits
        return hits

    def patch(self, path: str, old: str, new: str) -> dict:
        p = self._norm(path)
        if p not in self.files:
            return {"ok": False, "error": f"not_found: {p}"}
        cur = self.files[p]
        if old not in cur:
            return {"ok": False, "error": "target_not_found"}
        nxt = cur.replace(old, new, 1)
        if len(nxt.encode("utf-8")) > self.max_file_bytes:
            raise ValueError("VFS file exceeds max_file_bytes")
        self.files[p] = nxt
        return {"ok": True, "path": p, "bytes": len(nxt.encode("utf-8"))}
