"""Real-time Review Pause visual action guard for high-speed computer use."""
from __future__ import annotations

import asyncio
import hashlib
import json
import math
import os
import re
import shlex
import unicodedata
import secrets
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlparse

_ZERO_WIDTH_RE = re.compile(
    r"[\u200b\u200c\u200d\ufeff\u2060\u00ad\u034f\u115f\u1160\u17b4\u17b5\u2800\u3164\ufe00-\ufe0f\uffa0\U000e0100-\U000e01ef\x00]"
)
_UNTRUSTED_TAG_WORD_RE = re.compile(r"(untrusted_screen_text)\b([^>]*)(>?)", re.IGNORECASE)
_ENV_ASSIGN_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=.*$")


def strip_zero_width(text: str) -> str:
    """Strip zero-width, soft-hyphen, NUL, and Unicode Cf format obfuscation characters."""
    if not text:
        return ""
    cleaned = _ZERO_WIDTH_RE.sub("", text)
    if cleaned.isascii():
        return cleaned
    return "".join(ch for ch in cleaned if unicodedata.category(ch) != "Cf")


def space_zero_width(text: str) -> str:
    """Replace zero-width, soft-hyphen, NUL, and Unicode Cf chars with spaces."""
    if not text:
        return ""
    spaced = _ZERO_WIDTH_RE.sub(" ", text)
    if spaced.isascii():
        return spaced
    return "".join(" " if unicodedata.category(ch) == "Cf" else ch for ch in spaced)


_space_zero_width = space_zero_width


def neutralize_untrusted_tags(text: str) -> str:
    """Escape embedded `<untrusted_screen_text>` open/close tags in strictly O(n) time."""
    if not text:
        return ""
    cleaned = strip_zero_width(text)
    if "untrusted_screen_text" not in cleaned.lower():
        return cleaned
    out: list[str] = []
    pos = 0
    for m in _UNTRUSTED_TAG_WORD_RE.finditer(cleaned):
        word_start = m.start()
        j = word_start - 1
        while j >= pos and cleaned[j].isspace():
            j -= 1
        slash = ""
        if j >= pos and cleaned[j] == "/":
            slash = "/"
            j -= 1
            while j >= pos and cleaned[j].isspace():
                j -= 1
        if j >= pos and cleaned[j] == "<":
            out.append(cleaned[pos:j])
            out.append(f"&lt;{slash}{m.group(1)}{m.group(2)}{'&gt;' if m.group(3) else ''}")
            pos = m.end()
    out.append(cleaned[pos:])
    return "".join(out)


def wrap_untrusted_screen_text(text: str, *, label: str = "") -> str:
    """Wrap untrusted screen/window/AX text in delimiters after neutralizing embedded tags."""
    safe = neutralize_untrusted_tags(str(text or ""))
    tag = "untrusted_screen_text"
    if label:
        safe_lbl = re.sub(r"[^A-Za-z0-9_.:-]", "_", str(label))
        return f'<{tag} source="{safe_lbl}">{safe}</{tag}>'
    return f"<{tag}>{safe}</{tag}>"


# Irreversible / external-effect UI verbs across English + major non-English UI locales (OpenSky #957).
# Keep all alternatives strictly non-overlapping / linear-time; wrapped pipe-to-shell, rm, and chmod
# combinations are parsed in O(n) by _detect_destructive_shell() using _extract_shell_command().
DESTRUCTIVE_VERBS_RE = re.compile(
    r"(?:"
    r"\b("
    r"send|post|publish|tweet|reply|submit|deploy|merge|push|force[- ]push|"
    r"delete|confirm\s+deletion|remove|empty\s+trash|move\s+to\s+trash|uninstall|overwrite\s+file|approve\s+(?:pr|pull\s+request)|"
    r"rm\s+-(?:[rR][fF]|[fF][rR])\b|"
    r"erase\s+(?:all|disk|drive|data|everything|history|device|account|volume|partition|files?)|"
    r"wipe|format|destroy|drop\s+(?:table|database|schema|index)|truncate\s+table|"
    r"mkfs(?:\.\w+)?|dd\s+if=[^\n]*of=/dev/|"
    r"shred\b|kill\s+-9\b|shutdown\b|reboot\b|"
    r"purge|reset|factory\s+reset|"
    r"deactivate|terminate|revoke|grant\s+admin|"
    r"disable\s+(?:firewall|auth|authentication|security|encryption|backup|backups|mfa|2fa)|"
    r"pay|buy|purchase|checkout|place\s+order|confirm\s+order|transfer|wire|withdraw|"
    r"sign\s+out|log\s+out|close\s+account|cancel\s+subscription|"
    # German, French, Spanish, Portuguese, Italian
    r"senden|abschicken|l[öo]schen|entfernen|bezahlen|kaufen|bestellen|[üu]berweisen|"
    r"envoyer|publier|supprimer|effacer|payer|acheter|commander|virer|"
    r"enviar|publicar|eliminar|borrar|pagar|comprar|transferir|"
    r"inviare|eliminare|pagare|acquistare|bonifico|"
    # Russian
    r"отправить|опубликовать|удалить|стереть|оплатить|купить|перевести|"
    # Hebrew & Arabic
    r"שלח|מחק|שלם|קנה|העבר|إرسال|حذف|دفع|شراء|تحويل"
    r")\b"
    # CJK (no ASCII word boundaries)
    r"|(送信|削除|購入|支払|決済|振込|公開|投稿|发送|刪除|删除|支付|付款|购买|購買|转账|轉帳|发布|發布|전송|삭제|결제|구매|송금)"
    r")",
    re.IGNORECASE,
)

# Cross-OS terminal / shell-host identifiers where an unseen Return can execute a command.
TERMINAL_APPS: frozenset[str] = frozenset({
    # Linux Wayland / X11 app_id & WM_CLASS
    "kitty",
    "alacritty",
    "foot",
    "footclient",
    "wezterm",
    "org.wezfurlong.wezterm",
    "ghostty",
    "com.mitchellh.ghostty",
    "gnome-terminal",
    "gnome-terminal-server",
    "org.gnome.console",
    "kgx",
    "konsole",
    "org.kde.konsole",
    "xterm",
    "uxterm",
    "tilix",
    "terminator",
    "xfce4-terminal",
    "st",
    "urxvt",
    # macOS bundle IDs
    "com.apple.terminal",
    "com.googlecode.iterm2",
    "dev.warp.warp-stable",
    "net.kovidgoyal.kitty",
    "org.alacritty",
    "io.alacritty",
    "com.github.wez.wezterm",
    "co.zeit.hyper",
    # Windows executable names (lowercased)
    "powershell.exe",
    "pwsh.exe",
    "cmd.exe",
    "windowsterminal.exe",
    "wt.exe",
    "conhost.exe",
    "mintty.exe",
    "code.exe",
    "code - insiders.exe",
})

# Shells, script interpreters, and network/repo CLIs that require review when launched with args.
INTERPRETER_AND_NET_CMDS: frozenset[str] = frozenset({
    "sh",
    "bash",
    "zsh",
    "fish",
    "dash",
    "ash",
    "ksh",
    "csh",
    "tcsh",
    "cmd",
    "powershell",
    "pwsh",
    "python",
    "python3",
    "py",
    "node",
    "deno",
    "bun",
    "ruby",
    "perl",
    "php",
    "lua",
    "osascript",
    "curl",
    "wget",
    "git",
    "ssh",
    "scp",
    "rsync",
    "nc",
    "netcat",
    "socat",
    "eval",
    "env",
})


def _norm_bin_name(raw: str) -> str:
    base = os.path.basename(str(raw or "").strip().strip('"').strip("'").replace("\\", "/")).lower()
    if base.endswith(".exe"):
        base = base[:-4]
    return base


def is_terminal_app(app_id: str | None) -> bool:
    """Return True if ``app_id`` matches a known Linux, macOS, or Windows terminal/shell host."""
    norm = str(app_id or "").strip().lower()
    if not norm:
        return False
    if norm in TERMINAL_APPS:
        return True
    base = os.path.basename(norm.replace("\\", "/"))
    return base in TERMINAL_APPS


def is_shell_or_interpreter(command: str | None) -> bool:
    """Return True if ``command`` names a shell, script interpreter, or network/repo CLI."""
    norm = _norm_bin_name(command or "")
    return bool(norm) and norm in INTERPRETER_AND_NET_CMDS


def needs_command_review(app: str | None, args: str | None = None) -> bool:
    """Require review before launching shells, interpreters, or network/repo CLIs."""
    raw = str(app or "").strip()
    if not raw:
        return False
    if is_terminal_app(raw) or is_shell_or_interpreter(raw):
        return True
    has_args = bool(str(args or "").strip())
    if has_args and (raw.startswith(("/", "./", "../")) or ":\\" in raw):
        return True
    return False


def is_safe_open_url(url: str | None) -> bool:
    """Allow only explicit http/https/mailto URLs with no scheme-relative, UNC, or control tricks."""
    raw = str(url or "").strip()
    if not raw or any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in raw):
        return False
    if raw.startswith("//") or raw.startswith("\\") or "\\\\" in raw:
        return False
    parsed = urlparse(raw)
    scheme = (parsed.scheme or "").lower()
    if scheme in ("http", "https"):
        return bool(parsed.netloc and parsed.hostname)
    if scheme == "mailto":
        return bool(parsed.path and "@" in parsed.path)
    return False


def _is_dangerous_hotkey(keys: str | list[str] | None) -> str:
    """Return a matched label if a hotkey chord is high-impact/destructive."""
    if not keys:
        return ""
    if isinstance(keys, str):
        parts = [p.strip().lower() for p in re.split(r"[+\s,]+", keys) if p.strip()]
    else:
        parts = [str(p).strip().lower() for p in keys if str(p).strip()]
    if not parts:
        return ""
    canon: set[str] = set()
    for p in parts:
        if p in ("control", "control_l", "control_r"):
            canon.add("ctrl")
        elif p in ("shift_l", "shift_r"):
            canon.add("shift")
        elif p in ("alt_l", "alt_r"):
            canon.add("alt")
        elif p in ("super_l", "super_r", "meta", "cmd", "command"):
            canon.add("super")
        elif p == "del":
            canon.add("delete")
        elif p == "return":
            canon.add("enter")
        else:
            canon.add(p)
    has_mod = bool(canon & {"ctrl", "shift", "alt", "super"})
    if has_mod and "delete" in canon:
        return "+".join(sorted(canon))
    if {"alt", "f4"}.issubset(canon):
        return "alt+f4"
    if {"ctrl", "shift", "q"}.issubset(canon) or {"super", "shift", "q"}.issubset(canon):
        return "+".join(sorted(canon))
    if {"ctrl", "alt", "backspace"}.issubset(canon):
        return "alt+backspace+ctrl"
    if {"ctrl", "q"}.issubset(canon) or {"ctrl", "w"}.issubset(canon) or {"super", "w"}.issubset(canon):
        return "+".join(sorted(canon))
    if "enter" in canon and bool(canon & {"ctrl", "super"}):
        return "+".join(sorted(canon))
    return ""


_SHELL_WRAPPERS = frozenset({"sudo", "env", "command", "exec", "nice", "nohup", "timeout", "stdbuf", "setsid", "time", "busybox", "xargs"})
_SHELL_FLAG_WITH_ARG: dict[str, frozenset[str]] = {
    "sudo": frozenset({
        "-a", "--auth-type", "-u", "--user", "-U", "--other-user", "-g", "--group",
        "-h", "--host", "-C", "--close-from", "-p", "--prompt", "-r", "--role",
        "-t", "--type", "-T", "--command-timeout", "-D", "--chdir", "-R", "--chroot",
    }),
    "env": frozenset({"-a", "--argv0", "-u", "--unset", "-C", "--chdir"}),
    "nice": frozenset({"-n", "--adjustment"}),
    "timeout": frozenset({"-k", "--kill-after", "-s", "--signal"}),
    "exec": frozenset({"-a"}),
    "stdbuf": frozenset({"-i", "-o", "-e", "--input", "--output", "--error"}),
    "xargs": frozenset({"-I", "-i", "-L", "-l", "-n", "-P", "-s", "-d", "-E", "-a", "--delimiter", "--max-args", "--max-procs", "--arg-file"}),
}
_TIMEOUT_DURATION_RE = re.compile(r"^\d+(?:\.\d+)?[smhd]?$")
_CMD_SEGMENT_SPLIT_RE = re.compile(r"&&|\|\||[;\n]")
_FETCH_CMD_RE = re.compile(r"(?:^|\s|/)(?:curl|wget)(?:\s|$)", re.IGNORECASE)
_COMMAND_LOOKUP_RE = re.compile(r"^(?:/\S+/)?command(?:\s+-p)*\s+-[pvV]*[vV][pvV]*(?:\s|$)")
_PIPE_SHELL_TARGETS: frozenset[str] = frozenset({
    "sh", "bash", "zsh", "dash", "ash", "ksh", "csh", "tcsh",
    "fish", "python", "python3", "perl", "ruby", "node", "deno", "bun", "php", "lua", "osascript",
    "eval",
})
_ENV_SPLIT_DEPTH_LIMIT = 8
_ENV_SPLIT_SENTINEL = "__env_split_depth_limit__"


def _is_chmod_world_rwx(mode_tok: str) -> bool:
    """Return True if a chmod mode grants world read+write+execute (octal 777 or symbolic)."""
    t = mode_tok.strip().lower()
    if re.fullmatch(r"[0-7]*777", t):
        return True
    if not any(op in t for op in ("+", "=")):
        return False
    perms: dict[str, set[str]] = {"u": set(), "g": set(), "o": set()}
    for clause in t.split(","):
        m = re.fullmatch(r"([augo]*)([+-=])([rwx]+)", clause)
        if not m:
            return False
        who_s, op, flags = m.group(1) or "a", m.group(2), set(m.group(3))
        targets = ("u", "g", "o") if "a" in who_s else tuple(ch for ch in who_s if ch in "ugo")
        for tg in targets:
            if op == "+":
                perms[tg] |= flags
            elif op == "=":
                perms[tg] = set(flags)
            else:
                perms[tg] -= flags
    return {"r", "w", "x"}.issubset(perms["o"])


def _split_shell_tokens(text: str) -> list[str]:
    try:
        return shlex.split(text)
    except ValueError:
        return text.split()


def _parse_env_short_split(cur: str) -> tuple[bool, str | None]:
    """Check if an `env` short-flag bundle invokes `-S`, stopping before arg-taking flags (`-a`/`-u`/`-C`)."""
    if not (cur.startswith("-") and not cur.startswith("--")):
        return False, None
    arg_chars = {"a", "u", "C"}
    bundle = cur[1:]
    for idx, ch in enumerate(bundle):
        if ch in arg_chars:
            return False, None
        if ch == "S":
            rest = bundle[idx + 1 :]
            return True, (rest if rest else None)
    return False, None


_SUBSHELL_PREFIX_RE = re.compile(r"^[(\{]+\s*")


def _extract_shell_command(text: str) -> tuple[str, str]:
    """Extract leading executable token and remaining args from typed terminal text."""
    s = strip_zero_width(str(text or "")).strip()
    s = _SUBSHELL_PREFIX_RE.sub("", s).strip()
    if not s:
        return "", ""
    tokens = _split_shell_tokens(s)
    if not tokens:
        return "", ""
    # Strip trailing ')' / '}' from single-token subshells like `(bash)`.
    if len(tokens) == 1:
        tokens = [tokens[0].rstrip(")};")]
    i = 0
    expansions = 0

    def _expand_at(pos: int, payload: str, drop_count: int) -> bool:
        nonlocal tokens, expansions
        if expansions >= _ENV_SPLIT_DEPTH_LIMIT:
            return False
        expansions += 1
        expanded = _split_shell_tokens(payload)
        tokens = tokens[:pos] + expanded + tokens[pos + drop_count :]
        return True

    while i < len(tokens):
        tok = tokens[i]
        wrapper = _norm_bin_name(tok)
        if wrapper in _SHELL_WRAPPERS or _ENV_ASSIGN_RE.match(tok):
            arg_flags = _SHELL_FLAG_WITH_ARG.get(wrapper, frozenset())
            i += 1
            seen_duration = False
            while i < len(tokens):
                cur = tokens[i]
                if cur == "--":
                    i += 1
                    break
                if _ENV_ASSIGN_RE.match(cur):
                    i += 1
                    continue
                if wrapper == "env":
                    if cur in ("-S", "--split-string"):
                        if i + 1 < len(tokens):
                            if not _expand_at(i, tokens[i + 1], 2):
                                return "env", _ENV_SPLIT_SENTINEL
                            continue
                        i += 1
                        break
                    if cur.startswith("--split-string="):
                        if not _expand_at(i, cur.split("=", 1)[1], 1):
                            return "env", _ENV_SPLIT_SENTINEL
                        continue
                    has_split, inline_arg = _parse_env_short_split(cur)
                    if has_split:
                        if inline_arg is not None:
                            if not _expand_at(i, inline_arg, 1):
                                return "env", _ENV_SPLIT_SENTINEL
                            continue
                        if i + 1 < len(tokens):
                            if not _expand_at(i, tokens[i + 1], 2):
                                return "env", _ENV_SPLIT_SENTINEL
                            continue
                        i += 1
                        break
                    # Bundled short flag ending with arg-taking flag (`-ia fake`, `-iu HOME`).
                    if cur.startswith("-") and not cur.startswith("--") and len(cur) > 2 and cur[-1] in ("a", "u", "C"):
                        i += 2 if (i + 1 < len(tokens)) else 1
                        continue
                if cur.startswith("-"):
                    i += 1
                    if cur in arg_flags and i < len(tokens):
                        i += 1
                    continue
                if wrapper == "timeout" and not seen_duration and _TIMEOUT_DURATION_RE.match(cur):
                    seen_duration = True
                    i += 1
                    continue
                break
            continue
        break
    if i >= len(tokens):
        return tokens[0], " ".join(tokens[1:])
    return tokens[i].rstrip(")};"), " ".join(tokens[i + 1 :])


_COMPOUND_DEPTH_SENTINEL = "__compound_nesting_depth_limit__"


def _iter_pipe_rhs_segments(rhs: str, *, _max_expansions: int = 32) -> list[str]:
    """Return command segments receiving stdin on the RHS of a pipe.

    For plain commands, returns only the first segment before `;`/`&&`/`||`/newline.
    For compound subshell/brace groups like `(echo hi; bash)` or `{ echo hi; bash; }`,
    iteratively returns every segment inside the balanced group.
    """
    stack: list[str] = [rhs.lstrip()]
    out: list[str] = []
    expansions = 0
    while stack:
        s = stack.pop().lstrip()
        if not s:
            continue
        if s[0] not in ("(", "{"):
            first = _CMD_SEGMENT_SPLIT_RE.split(s, maxsplit=1)[0].strip()
            if first:
                out.append(first)
            continue
        expansions += 1
        if expansions > _max_expansions:
            out.append(_COMPOUND_DEPTH_SENTINEL)
            return out
        open_ch = s[0]
        close_ch = ")" if open_ch == "(" else "}"
        depth = 0
        in_single = False
        in_double = False
        escaped = False
        end_idx = len(s)
        for pos, ch in enumerate(s):
            if escaped:
                escaped = False
                continue
            if ch == "\\" and not in_single:
                escaped = True
                continue
            if ch == "'" and not in_double:
                in_single = not in_single
                continue
            if ch == '"' and not in_single:
                in_double = not in_double
                continue
            if in_single or in_double:
                continue
            if ch == open_ch:
                depth += 1
            elif ch == close_ch:
                depth -= 1
                if depth == 0:
                    end_idx = pos
                    break
        inner = s[1:end_idx]
        parts = [p.strip() for p in _CMD_SEGMENT_SPLIT_RE.split(inner) if p.strip()]
        for p in reversed(parts):
            if p[0] in ("(", "{"):
                stack.append(p)
            else:
                out.append(p)
    return out


def detect_destructive_shell(text: str) -> str:
    """Linear-time detector for pipe-to-shell, recursive-force rm, and recursive 777 chmod."""
    if not text:
        return ""
    low = text.lower()
    has_pipe_fetch = "|" in low and ("curl" in low or "wget" in low)
    has_shell_kw = "rm" in low or "chmod" in low or "env" in low
    if not has_pipe_fetch and not has_shell_kw:
        return ""
    pipe_parts = text.split("|")
    if has_pipe_fetch:
        seen_fetch = False
        for idx in range(len(pipe_parts) - 1):
            lhs_segs = _CMD_SEGMENT_SPLIT_RE.split(pipe_parts[idx])
            if len(lhs_segs) > 1:
                seen_fetch = False
            lhs_last = lhs_segs[-1].strip() if lhs_segs else ""
            if _FETCH_CMD_RE.search(lhs_last):
                seen_fetch = True
            if not seen_fetch:
                continue
            for rhs_seg in _iter_pipe_rhs_segments(pipe_parts[idx + 1]):
                if rhs_seg == _COMPOUND_DEPTH_SENTINEL:
                    return "compound_nesting_depth_limit"
                if _COMMAND_LOOKUP_RE.match(rhs_seg):
                    continue
                exe, rest = _extract_shell_command(rhs_seg)
                if rest == _ENV_SPLIT_SENTINEL:
                    return "env_split_string_depth_limit"
                if _norm_bin_name(exe) in _PIPE_SHELL_TARGETS:
                    return f"pipe_to_{_norm_bin_name(exe)}"

    if has_shell_kw:
        for pipe_part in pipe_parts:
            p_low = pipe_part.lower()
            if "rm" not in p_low and "chmod" not in p_low and "env" not in p_low:
                continue
            for seg in _CMD_SEGMENT_SPLIT_RE.split(pipe_part):
                seg = seg.strip()
                if not seg:
                    continue
                s_low = seg.lower()
                if "rm" not in s_low and "chmod" not in s_low and "env" not in s_low:
                    continue
                exe, args_str = _extract_shell_command(seg)
                if args_str == _ENV_SPLIT_SENTINEL:
                    return "env_split_string_depth_limit"
                cmd = _norm_bin_name(exe)
                if cmd == "rm":
                    has_r = False
                    has_f = False
                    for tok in args_str.split() if ("'" not in args_str and '"' not in args_str and "\\" not in args_str) else _split_shell_tokens(args_str):
                        if tok == "--":
                            break
                        if tok == "--recursive":
                            has_r = True
                        elif tok == "--force":
                            has_f = True
                        elif tok.startswith("-") and not tok.startswith("--"):
                            if "r" in tok[1:] or "R" in tok[1:]:
                                has_r = True
                            if "f" in tok[1:]:
                                has_f = True
                    if has_r and has_f:
                        return "rm -rf"
                elif cmd == "chmod":
                    has_r = False
                    has_777 = False
                    for tok in args_str.split() if ("'" not in args_str and '"' not in args_str and "\\" not in args_str) else _split_shell_tokens(args_str):
                        if tok == "--":
                            break
                        if tok == "--recursive":
                            has_r = True
                        elif tok.startswith("-") and not tok.startswith("--"):
                            if "r" in tok[1:] or "R" in tok[1:]:
                                has_r = True
                        elif _is_chmod_world_rwx(tok):
                            has_777 = True
                    if has_r and has_777:
                        return "chmod -R 777"
    return ""


_detect_destructive_shell = detect_destructive_shell


def is_valid_confidence(value: object) -> bool:
    """Reject booleans, NaN, infinities, and out-of-range values for safety confidence scores."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    f = float(value)
    return math.isfinite(f) and 0.0 <= f <= 1.0


@dataclass
class SafetyVerdict:
    """Decision returned by ActionSafetyGuard before executing an input action."""

    safe: bool
    risk_level: str  # "safe" | "review" | "blocked"
    matched_term: str = ""
    source: str = ""
    reason: str = ""
    action_type: str = "click"
    target_label: str = ""
    approval_token: str = ""

    def to_review_prompt(self, *, include_token: bool = True) -> dict[str, Any]:
        """Structured non-blocking Review Pause payload for MCP/CLI clients (DeskDive #374).

        Set ``include_token=False`` for untrusted/remote LLM tool callers so the model cannot
        self-approve a destructive action without out-of-band human confirmation.
        """
        payload: dict[str, Any] = {
            "status": "review_required",
            "action_type": self.action_type,
            "target": self.target_label,
            "matched_term": self.matched_term,
            "source": self.source,
            "reason": self.reason,
        }
        if include_token:
            payload["approval_token"] = self.approval_token
            payload["resume_hint"] = (
                f"Ask the human to confirm '{self.action_type}' on '{self.target_label}', "
                "then re-call with approval_token=<approval_token>."
            )
        else:
            payload["approval_required"] = True
            payload["resume_hint"] = (
                f"Blocked awaiting out-of-band human approval for '{self.action_type}' on "
                f"'{self.target_label}' (headless callers must obtain approval via an in-process "
                "Seatbox UI such as command_bar/pip_cockpit or an authorized out-of-band host "
                "controller holding the approval store)."
            )
        return payload


class ApprovalTokenStore:
    """One-time SHA-256 context-bound approval tokens for Review Pause resume.

    Binds approvals to `(action_type, target_label)` plus ALL supplied non-empty execution
    context keys serialized canonically as sorted JSON. Any material change in the bound
    context rejects and expires the single-use approval.
    """

    def __init__(self, ttl_seconds: float = 180.0) -> None:
        self.ttl_seconds = max(5.0, float(ttl_seconds))
        self._tokens: dict[str, tuple[str, str, float]] = {}

    @staticmethod
    def _base_fingerprint(action_type: str, target_label: str) -> str:
        base = f"{action_type.strip().lower()}::{target_label.strip().lower()}"
        return hashlib.sha256(base.encode("utf-8")).hexdigest()

    @classmethod
    def _canonicalize_value(cls, value: Any) -> Any:
        if isinstance(value, dict):
            out: dict[str, Any] = {}
            for k, v in sorted(value.items(), key=lambda kv: str(kv[0]).strip()):
                if v in (None, ""):
                    continue
                canon_v = cls._canonicalize_value(v)
                if canon_v in (None, "", {}):
                    continue
                out[str(k).strip()] = canon_v
            return out
        if isinstance(value, (list, tuple)):
            return [cls._canonicalize_value(v) for v in value]
        if isinstance(value, (set, frozenset)):
            items = [cls._canonicalize_value(v) for v in value]
            return sorted(items, key=lambda x: json.dumps(x, sort_keys=True, separators=(",", ":"), ensure_ascii=True))
        if isinstance(value, str):
            return value.strip().lower()
        if isinstance(value, (bool, int, float)):
            return value
        return str(value).strip().lower()

    @classmethod
    def _context_fingerprint(cls, context: dict[str, Any] | None = None) -> str:
        if not context:
            return ""
        canon = cls._canonicalize_value(context)
        if not canon:
            return ""
        blob = json.dumps(canon, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    @classmethod
    def _fingerprint(
        cls,
        action_type: str,
        target_label: str,
        *,
        context: dict[str, Any] | None = None,
    ) -> str:
        base_fp = cls._base_fingerprint(action_type, target_label)
        ctx_fp = cls._context_fingerprint(context)
        return hashlib.sha256(f"{base_fp}::{ctx_fp}".encode()).hexdigest() if ctx_fp else base_fp

    def issue(
        self,
        action_type: str,
        target_label: str,
        *,
        context: dict[str, Any] | None = None,
    ) -> str:
        now = time.monotonic()
        self._prune(now)
        base_fp = self._base_fingerprint(action_type, target_label)
        ctx_fp = self._context_fingerprint(context)
        fp = self._fingerprint(action_type, target_label, context=context)
        tok = f"skv_apv_{secrets.token_hex(8)}_{fp[:12]}"
        self._tokens[tok] = (base_fp, ctx_fp, now + self.ttl_seconds)
        return tok

    def consume(
        self,
        token: str,
        action_type: str,
        target_label: str,
        *,
        context: dict[str, Any] | None = None,
    ) -> bool:
        tok = str(token or "").strip()
        if not tok:
            return False
        now = time.monotonic()
        self._prune(now)
        entry = self._tokens.get(tok)
        if entry is None:
            return False
        expected_base_fp, expected_ctx_fp, exp = entry
        if now > exp:
            self._tokens.pop(tok, None)
            return False
        # Wrong target does not consume the token; material context drift on the same target expires it.
        if expected_base_fp != self._base_fingerprint(action_type, target_label):
            return False
        if expected_ctx_fp != self._context_fingerprint(context):
            self._tokens.pop(tok, None)
            return False
        self._tokens.pop(tok, None)
        return True

    def _prune(self, now: float) -> None:
        expired = [k for k, (_, _, exp) in self._tokens.items() if now > exp]
        for k in expired:
            self._tokens.pop(k, None)


_GLOBAL_APPROVAL_TOKENS = ApprovalTokenStore()


def get_approval_token_store() -> ApprovalTokenStore:
    return _GLOBAL_APPROVAL_TOKENS


class ActionSafetyGuard:
    """Fast local gate that triggers a Review Pause on irreversible UI targets.

    Zero latency overhead on benign clicks: checks the target description and any known
    AX/DOM/OCR label in microseconds via regex, only pausing when a destructive verb hits.
    """

    def __init__(
        self,
        *,
        pattern: re.Pattern[str] = DESTRUCTIVE_VERBS_RE,
        review_mode: str = "block",  # "block" | "countdown_cancel" | "callback"
        review_seconds: float = 3.0,
        approval_callback: Callable[[SafetyVerdict], Awaitable[bool]] | None = None,
        approval_token: str = "",
        token_store: ApprovalTokenStore | None = None,
    ) -> None:
        self.pattern = pattern
        self.review_mode = review_mode
        self.review_seconds = max(0.0, float(review_seconds))
        self.approval_callback = approval_callback
        self.approval_token = str(approval_token or "").strip()
        self.token_store = token_store or _GLOBAL_APPROVAL_TOKENS

    def inspect(
        self,
        *,
        target_label: str = "",
        ax_label: str = "",
        ocr_text: str = "",
        action_type: str = "click",
        context: dict[str, Any] | None = None,
        active_app: str = "",
        keys: str | list[str] = "",
        url: str = "",
        confidence: object = None,
    ) -> SafetyVerdict:
        """Inspect all available labels, keys, URLs, app context, and confidence in microseconds."""
        if action_type in ("move", "scroll", "sleep", "wait", "capture"):
            return SafetyVerdict(safe=True, risk_level="safe", action_type=action_type, target_label=target_label)

        if confidence is not None and not is_valid_confidence(confidence):
            return SafetyVerdict(
                safe=False,
                risk_level="blocked",
                matched_term="invalid_confidence",
                source="confidence",
                reason="invalid_confidence_score",
                action_type=action_type,
                target_label=target_label,
            )

        if url and not is_safe_open_url(url):
            return SafetyVerdict(
                safe=False,
                risk_level="blocked",
                matched_term="unsafe_url",
                source="url",
                reason="unsafe_url_scheme_or_syntax",
                action_type=action_type,
                target_label=url,
            )

        def _review_or_approve(matched_term: str, source: str, label_out: str, reason: str) -> SafetyVerdict:
            if self.approval_token and self.token_store.consume(
                self.approval_token,
                action_type,
                label_out,
                context=context,
            ):
                self.approval_token = ""
                return SafetyVerdict(
                    safe=True,
                    risk_level="safe",
                    matched_term=matched_term,
                    source=source,
                    reason="approved_by_token",
                    action_type=action_type,
                    target_label=label_out,
                )
            tok = self.token_store.issue(action_type, label_out, context=context)
            return SafetyVerdict(
                safe=False,
                risk_level="review",
                matched_term=matched_term,
                source=source,
                reason=reason,
                action_type=action_type,
                target_label=label_out,
                approval_token=tok,
            )

        clean_target = strip_zero_width(target_label)

        if keys:
            danger_chord = _is_dangerous_hotkey(keys)
            if danger_chord:
                label_out = clean_target or (keys if isinstance(keys, str) else "+".join(str(k) for k in keys))
                return _review_or_approve(
                    danger_chord,
                    "keys",
                    label_out,
                    f"destructive_hotkey_detected:{danger_chord}",
                )

        if action_type in ("type", "type_text", "text") and clean_target:
            cmd_tok, cmd_args = _extract_shell_command(clean_target)
            in_terminal = bool(active_app) and is_terminal_app(active_app)
            if in_terminal and (
                "\n" in clean_target
                or "\r" in clean_target
                or is_shell_or_interpreter(cmd_tok)
                or needs_command_review(cmd_tok, cmd_args)
            ):
                term = cmd_tok.lower() if cmd_tok else "terminal_command"
                return _review_or_approve(
                    term,
                    "terminal",
                    clean_target,
                    f"terminal_command_review:{term}",
                )

        for src, raw_text in (("target", target_label), ("ax", ax_label), ("ocr", ocr_text)):
            if not raw_text:
                continue
            # Check both zero-width-deleted and space-substituted variants so both
            # "De\u200blete" and "Drop\u200btable" are caught. Only run space_zero_width
            # when strip_zero_width actually removed obfuscation characters.
            raw_str = raw_text if isinstance(raw_text, str) else str(raw_text)
            stripped = clean_target if src == "target" and isinstance(raw_text, str) else strip_zero_width(raw_str)
            candidates = (stripped,) if len(stripped) == len(raw_str) else (stripped, space_zero_width(raw_str))
            for text in candidates:
                shell_term = _detect_destructive_shell(text)
                if shell_term:
                    return _review_or_approve(
                        shell_term,
                        src,
                        clean_target or text,
                        f"destructive_action_detected:{shell_term}",
                    )
                m = self.pattern.search(text)
                if m:
                    term = (m.group(1) or m.group(2) or m.group(0)).lower()
                    label_out = target_label or candidates[0]
                    return _review_or_approve(
                        term,
                        src,
                        label_out,
                        f"destructive_action_detected:{term}",
                    )
        return SafetyVerdict(safe=True, risk_level="safe", action_type=action_type, target_label=target_label)

    async def gate(
        self,
        verdict: SafetyVerdict,
        *,
        overlay: Any = None,
        bbox: tuple[float, float, float, float] | None = None,
        abort_event: asyncio.Event | None = None,
    ) -> tuple[bool, SafetyVerdict]:
        """Enforce a Review Pause if `verdict.safe` is False. Returns (allowed, final_verdict)."""
        if verdict.safe:
            return True, verdict

        if overlay is not None:
            if bbox is not None:
                await overlay.box(*bbox, color="red", label=f"REVIEW PAUSE: {verdict.matched_term}")
            await overlay.status("review", f"Review Pause: blocked '{verdict.matched_term}' (requires confirmation)")

        if self.review_mode == "callback" and self.approval_callback is not None:
            approved = bool(await self.approval_callback(verdict))
            if approved:
                return True, SafetyVerdict(
                    safe=True,
                    risk_level="safe",
                    matched_term=verdict.matched_term,
                    source=verdict.source,
                    reason="approved_by_callback",
                )
            return False, SafetyVerdict(
                safe=False,
                risk_level="blocked",
                matched_term=verdict.matched_term,
                source=verdict.source,
                reason="denied_by_callback",
            )

        if self.review_mode == "prompt":
            from .confirm_ui import request_user_approval

            approved = await request_user_approval(verdict, ui_callback=self.approval_callback)
            if approved:
                return True, SafetyVerdict(
                    safe=True,
                    risk_level="safe",
                    matched_term=verdict.matched_term,
                    source=verdict.source,
                    reason="approved_by_prompt",
                )
            return False, SafetyVerdict(
                safe=False,
                risk_level="blocked",
                matched_term=verdict.matched_term,
                source=verdict.source,
                reason="denied_by_prompt",
            )

        if self.review_mode == "countdown_cancel":
            # Hold visually for review_seconds, then fail-closed (never auto-executes destructive click).
            deadline = asyncio.get_running_loop().time() + self.review_seconds
            while asyncio.get_running_loop().time() < deadline:
                if abort_event is not None and abort_event.is_set():
                    break
                await asyncio.sleep(0.05)

        return False, SafetyVerdict(
            safe=False,
            risk_level="blocked",
            matched_term=verdict.matched_term,
            source=verdict.source,
            reason=f"review_pause_blocked:{verdict.matched_term}",
            action_type=verdict.action_type,
            target_label=verdict.target_label,
            approval_token=verdict.approval_token,
        )


def inspect_action_dict(
    guard: ActionSafetyGuard,
    action: dict[str, Any],
    *,
    active_app: str = "",
    context: dict[str, Any] | None = None,
) -> SafetyVerdict:
    """Inspect a raw MCP/HTTP/WS executor action dict using ActionSafetyGuard."""
    atype = str(action.get("type") or "").strip().lower()
    raw_url = action.get("url")
    if raw_url is None and atype in ("navigate", "open_url"):
        raw_url = action.get("target") or action.get("href")
    url_str = str(raw_url).strip() if raw_url is not None else ""
    payload_fields: list[tuple[str, str]] = []
    seen_fields: set[tuple[str, str]] = set()
    for field_name in ("label", "target", "text", "value", "command", "cmd", "url"):
        raw_val = action.get(field_name)
        if not isinstance(raw_val, str) or not raw_val:
            continue
        field_eff_type = (
            "type_text"
            if atype == "text" or (atype == "terminal_run" and field_name in ("command", "cmd"))
            else atype
        )
        key = (field_eff_type, raw_val)
        if key not in seen_fields:
            seen_fields.add(key)
            payload_fields.append(key)
    eff_type = "type_text" if atype == "text" else atype
    if not payload_fields:
        payload_fields.append((eff_type, ""))
    keys: str | list[str] = ""
    if atype in ("hotkey", "press", "key", "hold"):
        raw_keys = action.get("keys")
        if raw_keys is None:
            raw_keys = action.get("key") or action.get("name")
        if isinstance(raw_keys, list):
            keys = [str(k) for k in raw_keys]
        elif raw_keys is not None:
            keys = str(raw_keys)
    last_verdict = SafetyVerdict(safe=True, risk_level="safe", action_type=eff_type, target_label="")
    for idx, (field_eff_type, field_val) in enumerate(payload_fields):
        verdict = guard.inspect(
            target_label=field_val,
            action_type=field_eff_type,
            active_app=active_app,
            keys=keys if idx == 0 else "",
            url=url_str if idx == 0 else "",
            confidence=action.get("confidence") if idx == 0 else None,
            context=context,
        )
        if not verdict.safe:
            return verdict
        last_verdict = verdict
    return last_verdict
