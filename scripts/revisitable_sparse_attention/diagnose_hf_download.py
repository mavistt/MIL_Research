"""Diagnose one gated/public Hugging Face dataset file without exposing tokens."""

from __future__ import annotations

import argparse
import json
import socket
from pathlib import Path
from urllib.parse import urlparse

import requests
from huggingface_hub import hf_hub_download


SAFE_HEADERS = {
    "content-type",
    "location",
    "www-authenticate",
    "x-error-code",
    "x-error-message",
    "x-request-id",
    "x-linked-size",
    "x-xet-hash",
}


def request_diagnostic(url: str) -> dict[str, object]:
    try:
        response = requests.get(url, allow_redirects=True, stream=True, timeout=60)
        history = [
            {
                "status_code": item.status_code,
                "url": item.url,
                "hostname": urlparse(item.url).hostname,
                "location": item.headers.get("location"),
            }
            for item in response.history
        ]
        headers = {
            key.lower(): value
            for key, value in response.headers.items()
            if key.lower() in SAFE_HEADERS
        }
        response.close()
        return {
            "status_code": response.status_code,
            "url": url,
            "effective_url": str(response.url),
            "effective_hostname": urlparse(str(response.url)).hostname,
            "redirect_count": len(response.history),
            "history": history,
            "headers": headers,
        }
    except Exception as exc:  # diagnostic boundary: preserve exact class/message
        return {
            "status_code": None,
            "url": url,
            "effective_url": None,
            "effective_hostname": None,
            "redirect_count": None,
            "history": [],
            "exception_type": type(exc).__name__,
            "exception_message": str(exc),
        }


def connectivity(hostname: str) -> dict[str, object]:
    result: dict[str, object] = {"hostname": hostname}
    try:
        addresses = sorted({item[4][0] for item in socket.getaddrinfo(hostname, 443, type=socket.SOCK_STREAM)})
        result["dns_addresses"] = addresses
    except Exception as exc:
        result["dns_exception_type"] = type(exc).__name__
        result["dns_exception_message"] = str(exc)
        return result
    for address in result.get("dns_addresses", []):
        try:
            with socket.create_connection((address, 443), timeout=10):
                result.setdefault("tcp443_success", []).append(address)
        except Exception as exc:
            result.setdefault("tcp443_failures", []).append(
                {"address": address, "exception_type": type(exc).__name__, "message": str(exc)}
            )
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-id", required=True)
    parser.add_argument("--filename", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    url = f"https://huggingface.co/datasets/{args.repo_id}/resolve/main/{args.filename}"

    output: dict[str, object] = {
        "repo_id": args.repo_id,
        "filename": args.filename,
        "resolve_url": url,
        "http": request_diagnostic(url),
        "connectivity": [
            connectivity(host)
            for host in ("huggingface.co", "cas-server.xethub.hf.co", "transfer.xethub.hf.co")
        ],
    }
    try:
        downloaded = hf_hub_download(
            repo_id=args.repo_id,
            repo_type="dataset",
            filename=args.filename,
            local_dir=str(args.output_dir / "hf_download"),
            local_dir_use_symlinks=False,
        )
        output["hf_hub_download"] = {"status": "success", "path": downloaded}
    except Exception as exc:  # diagnostic boundary: preserve exact class/message
        response = getattr(exc, "response", None)
        output["hf_hub_download"] = {
            "status": "failure",
            "exception_type": type(exc).__name__,
            "exception_message": str(exc),
            "status_code": getattr(response, "status_code", None),
            "request_url": (
                str(getattr(getattr(response, "request", None), "url"))
                if getattr(getattr(response, "request", None), "url", None) is not None
                else None
            ),
            "response_headers": {
                key.lower(): value
                for key, value in getattr(response, "headers", {}).items()
                if key.lower() in SAFE_HEADERS
            },
        }

    output_path = args.output_dir / "hf_download_diagnostic.json"
    output_path.write_text(json.dumps(output, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(output, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
