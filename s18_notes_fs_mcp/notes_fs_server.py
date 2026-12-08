import os
from pathlib import Path
from mcp.server.fastmcp import FastMCP

BASE_DIR = Path(__file__).resolve().parent
SANDBOX_DIR = (BASE_DIR / "notes_sandbox").resolve()
MAX_NOTE_CHARS = 2000

mcp = FastMCP("NotesSandboxServer")


def _resolve_sandbox_note(name: str, require_md: bool = True) -> Path:
    """
    Strictly resolve a note path inside SANDBOX_DIR using Path.resolve() and is_relative_to().
    Raises ValueError on any traversal, absolute path, subdirectory escape, or invalid extension.
    """
    if not name or not isinstance(name, str):
        raise ValueError("Note name must be a non-empty string.")

    raw = name.strip()
    if not raw or "\x00" in raw:
        raise ValueError("Invalid characters in note name.")

    # Reject Windows/Unix path separators or parent references immediately as well as via resolve()
    candidate_input = Path(raw)
    if candidate_input.is_absolute():
        raise ValueError(f"Absolute paths are forbidden: '{name}'.")

    # Resolve target against SANDBOX_DIR and verify containment via is_relative_to
    resolved_target = (SANDBOX_DIR / candidate_input).resolve()
    if not resolved_target.is_relative_to(SANDBOX_DIR) or resolved_target == SANDBOX_DIR:
        raise ValueError(f"Path escapes sandbox directory: '{name}'.")

    # Enforce flat files inside notes_sandbox (no nested directories)
    if resolved_target.parent != SANDBOX_DIR:
        raise ValueError(f"Subdirectories are not allowed inside sandbox: '{name}'.")

    if require_md and resolved_target.suffix.lower() != ".md":
        raise ValueError(f"Only '.md' markdown files are allowed (got '{resolved_target.name}').")

    return resolved_target


@mcp.tool()
def list_notes() -> dict:
    """List all markdown (.md) notes inside the notes_sandbox directory."""
    SANDBOX_DIR.mkdir(parents=True, exist_ok=True)
    files = sorted(
        p.name
        for p in SANDBOX_DIR.iterdir()
        if p.is_file() and p.resolve().is_relative_to(SANDBOX_DIR) and p.suffix.lower() == ".md"
    )
    return {
        "ok": True,
        "count": len(files),
        "notes": files,
    }


@mcp.tool()
def read_note(name: str) -> dict:
    """Read a markdown (.md) note from notes_sandbox by filename."""
    try:
        target = _resolve_sandbox_note(name, require_md=True)
    except ValueError as exc:
        return {"ok": False, "error": str(exc)}

    if not target.exists() or not target.is_file():
        return {"ok": False, "error": f"Note not found in sandbox: '{name}'."}

    content = target.read_text(encoding="utf-8")
    return {
        "ok": True,
        "name": target.name,
        "chars": len(content),
        "content": content,
    }


@mcp.tool()
def search_notes(keyword: str) -> dict:
    """Search all markdown notes in notes_sandbox for a case-insensitive keyword."""
    if not keyword or not str(keyword).strip():
        return {"ok": False, "error": "Keyword must be a non-empty string."}

    kw = str(keyword).strip().lower()
    SANDBOX_DIR.mkdir(parents=True, exist_ok=True)
    matches = []

    for p in sorted(SANDBOX_DIR.iterdir()):
        if not (p.is_file() and p.resolve().is_relative_to(SANDBOX_DIR) and p.suffix.lower() == ".md"):
            continue
        text = p.read_text(encoding="utf-8")
        if kw in text.lower() or kw in p.name.lower():
            matching_lines = [line.strip() for line in text.splitlines() if kw in line.lower()]
            matches.append({
                "name": p.name,
                "match_count": len(matching_lines),
                "snippets": matching_lines[:3],
            })

    return {
        "ok": True,
        "keyword": str(keyword).strip(),
        "matched_notes_count": len(matches),
        "matches": matches,
    }


@mcp.tool()
def write_note(name: str, text: str) -> dict:
    """
    Create a new '.md' note inside notes_sandbox.
    Accepts only '.md' names, text up to 2,000 characters, and refuses to overwrite existing files.
    """
    try:
        target = _resolve_sandbox_note(name, require_md=True)
    except ValueError as exc:
        return {"ok": False, "error": str(exc)}

    if not isinstance(text, str) or not text.strip():
        return {"ok": False, "error": "Note text must be a non-empty string."}

    if len(text) > MAX_NOTE_CHARS:
        return {
            "ok": False,
            "error": f"Note text exceeds {MAX_NOTE_CHARS} characters (got {len(text)} chars).",
        }

    if target.exists():
        return {
            "ok": False,
            "error": f"Refusing to overwrite existing note: '{target.name}'.",
        }

    SANDBOX_DIR.mkdir(parents=True, exist_ok=True)
    target.write_text(text, encoding="utf-8")
    return {
        "ok": True,
        "name": target.name,
        "chars_written": len(text),
    }


if __name__ == "__main__":
    mcp.run(transport="stdio")
