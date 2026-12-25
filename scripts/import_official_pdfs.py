#!/usr/bin/env python3
"""把官方 pdf/ 目录批量上传到 Research Assistant 服务并等待解析完成。"""
from __future__ import annotations

import argparse
import json
import mimetypes
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def find_pdfs(pdf_dir: Path) -> list[Path]:
    if not pdf_dir.exists():
        return []
    return sorted(p for p in pdf_dir.rglob("*") if p.is_file() and p.suffix.lower() == ".pdf")


def multipart(files: list[Path]) -> tuple[bytes, str]:
    boundary = f"----ResearchAssistant{uuid.uuid4().hex}"
    chunks: list[bytes] = []
    for path in files:
        name = path.name
        ascii_name = name.encode("ascii", "ignore").decode() or "paper.pdf"
        encoded = urllib.parse.quote(name, safe="")
        content_type = mimetypes.guess_type(name)[0] or "application/pdf"
        chunks.append(f"--{boundary}\r\n".encode("utf-8"))
        chunks.append(
            (f'Content-Disposition: form-data; name="files"; filename="{ascii_name}"; '
             f"filename*=UTF-8''{encoded}\r\n").encode("utf-8")
        )
        chunks.append(f"Content-Type: {content_type}\r\n\r\n".encode("utf-8"))
        chunks.append(path.read_bytes())
        chunks.append(b"\r\n")
    chunks.append(f"--{boundary}--\r\n".encode("utf-8"))
    return b"".join(chunks), boundary


def request_json(method: str, url: str, *, data: bytes | None = None,
                 headers: dict[str, str] | None = None, timeout: int = 300):
    req = urllib.request.Request(url, data=data, method=method, headers=headers or {})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as response:
            raw = response.read()
            return json.loads(raw.decode("utf-8")) if raw else {}
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code} {url}: {raw[:500]}") from None
    except urllib.error.URLError as exc:
        raise RuntimeError(f"无法连接 {url}: {exc.reason}") from None


def upload_batch(base_url: str, files: list[Path]) -> dict:
    body, boundary = multipart(files)
    return request_json(
        "POST",
        f"{base_url}/api/papers/upload",
        data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        timeout=600,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="批量导入官方 pdf/ 测试用例")
    parser.add_argument("--pdf-dir", default=str(ROOT / "pdf"), help="PDF 根目录（递归扫描）")
    parser.add_argument("--base-url", default=os.getenv("RA_BASE_URL", "http://127.0.0.1:8000"))
    parser.add_argument("--batch-size", type=int, default=10, help="每批上传文件数")
    parser.add_argument("--timeout", type=int, default=1800, help="最大等待秒数")
    parser.add_argument("--poll", type=float, default=2.0, help="状态轮询间隔")
    parser.add_argument("--dry-run", action="store_true", help="仅列出待导入文件")
    args = parser.parse_args()

    base_url = args.base_url.rstrip("/")
    pdf_dir = Path(args.pdf_dir).expanduser()
    files = find_pdfs(pdf_dir)
    if not files:
        print(f"[official-pdf] 未在 {pdf_dir} 找到 PDF，请先放入官方测试用例。", file=sys.stderr)
        return 1

    print(f"[official-pdf] dir={pdf_dir} files={len(files)} base_url={base_url}")
    for path in files:
        print(f"  - {path.relative_to(pdf_dir)} ({path.stat().st_size / 1024 / 1024:.2f} MB)")
    if args.dry_run:
        return 0

    batch_size = max(1, min(20, int(args.batch_size)))
    ids: list[str] = []
    upload_errors: list[dict] = []
    for start in range(0, len(files), batch_size):
        batch = files[start:start + batch_size]
        print(f"[upload] {start + 1}-{start + len(batch)} / {len(files)}")
        try:
            payload = upload_batch(base_url, batch)
        except Exception as exc:  # noqa: BLE001
            upload_errors.append({"files": [p.name for p in batch], "error": str(exc)})
            continue
        for item in payload.get("items", []):
            if item.get("error"):
                upload_errors.append(item)
                continue
            paper = item.get("paper") or {}
            pid = paper.get("id")
            if pid:
                ids.append(str(pid))
            print(f"  {paper.get('filename') or item.get('filename')}: "
                  f"{'duplicate' if not item.get('created', True) else 'created'} id={pid}")

    ids = list(dict.fromkeys(ids))
    if not ids:
        print(json.dumps({"uploaded": 0, "errors": upload_errors}, ensure_ascii=False, indent=2))
        return 1

    deadline = time.time() + max(10, args.timeout)
    statuses: dict[str, str] = {}
    while time.time() < deadline:
        listing = request_json("GET", f"{base_url}/api/papers?limit=1000", timeout=120)
        by_id = {str(item.get("id")): item for item in listing.get("items", [])}
        pending = 0
        for pid in ids:
            item = by_id.get(pid, {})
            status = str(item.get("status") or "unknown")
            statuses[pid] = status
            if status in ("queued", "parsing", "unknown"):
                pending += 1
        print(f"[poll] ready={sum(1 for s in statuses.values() if s == 'ready')} "
              f"failed={sum(1 for s in statuses.values() if s == 'failed')} pending={pending}")
        if not pending:
            break
        time.sleep(max(0.2, args.poll))
    else:
        upload_errors.append({"error": f"等待解析超时（{args.timeout}s）", "ids": ids})

    ready = sum(1 for pid in ids if statuses.get(pid) == "ready")
    failed = sum(1 for pid in ids if statuses.get(pid) == "failed")
    summary = {
        "base_url": base_url,
        "pdf_dir": str(pdf_dir),
        "files_scanned": len(files),
        "uploaded_ids": len(ids),
        "ready": ready,
        "failed": failed,
        "upload_errors": upload_errors,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if failed == 0 and not upload_errors and ready == len(ids) else 1


if __name__ == "__main__":
    raise SystemExit(main())
