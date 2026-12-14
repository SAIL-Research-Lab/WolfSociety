"""Bounded, provenance-preserving acquisition and audit of public stage-1 data.

No credentials, trading, model calls, or remote code execution are used.
Run ``python -m wolfbench.core.data_audit --help`` for offline audit/fetch.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import stat
import subprocess
import zipfile
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from urllib.parse import quote, urljoin, urlsplit

import networkx as nx
import pandas as pd

from wolfbench.artifacts import file_sha256 as sha256
from wolfbench.artifacts import read_json

CAP_BYTES = 150_000_000  # Explicit stage-1 authorization; includes archive bytes.
WSB_REPO = "RiegelGestr/WSBCausality"
MEME_REPO = "danielverd/meme-stocks"
MEME_COMMIT = "91c5e121bd1a8d53d1f14aa8225c367a81aa05d6"  # v1.1 tag, verified Git refs endpoint.
MEME_SMALL_FILES = [
    "GME/GME0edgelist.csv",
    "data and code/GME.csv",
    "README.md",
    "data and code/daily-edgelists.py",
    "data and code/createRTlist.py",
]
METADATA = {
    "wsb_commit.json": f"https://api.github.com/repos/{WSB_REPO}/commits/main",
    "lobster_samples.html": "https://php.lobsterdata.com/info/DataSamples.php",
    "lobster_structure.html": "https://php.lobsterdata.com/info/DataStructure.php",
    "zenodo_11664235.json": "https://zenodo.org/api/records/11664235",
}
WSB_FILES = [
    "README.md",
    "LICENSE",
    "main/data/GME_all_signals.csv",
    "main/data/GME_input_ccm.csv",
    "main/data/GME_input_dcca.csv",
    "main/data/AMC_input_ccm.csv",
    "main/data/BB_input_ccm.csv",
    "main/data/NOK_input_ccm.csv",
    "main/data/WSB_portfolio.csv",
    "main/data/market_cap_GME.csv",
    "main/data/posts_reply_speed.csv",
    "main/data/users_stocks_jaccard_overlap.csv",
    "main/data/screenshot_ocr.csv",
    "main/fig_1.py",
]


def contained_artifact(root: Path, relative: str) -> Path:
    """Reject aliases, traversal and symlink escapes before opening evidence."""
    if (
        not isinstance(relative, str)
        or not relative
        or "\\" in relative
        or relative != relative.strip()
        or ":" in relative
        or any(part in {"", ".", ".."} for part in relative.split("/"))
        or PurePosixPath(relative).is_absolute()
    ):
        raise ValueError("artifact path must be a canonical relative path")
    root = Path(root).resolve()
    path = (root / relative).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError("artifact is missing or outside evidence root")
    return path


def save_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


class Downloader:
    """TLS-verified system curl; cache checksums prevent silent replacement."""

    def __init__(self, root: Path, cap: int = CAP_BYTES):
        if type(cap) is not int or cap <= 0 or cap > CAP_BYTES:
            raise ValueError("cap must be positive and at most 150,000,000 bytes")
        self.root, self.cap = root.resolve(), cap
        root.mkdir(parents=True, exist_ok=True)
        self.log_path = root / "download_manifest.json"
        self.log = (
            read_json(self.log_path)
            if self.log_path.exists()
            else {"schema_version": 1, "cap_bytes": cap, "files": [], "attempts": []}
        )
        if (
            not isinstance(self.log, dict)
            or not isinstance(self.log.get("files"), list)
            or not isinstance(self.log.get("attempts"), list)
        ):
            raise ValueError("invalid download manifest lists")
        if any(not isinstance(x, dict) for x in self.log["attempts"] + self.log["files"]):
            raise ValueError("invalid download manifest entries")
        amounts = [x.get("body_bytes") for x in self.log["attempts"]]
        if any(type(n) is not int or n < 0 for n in amounts):
            raise ValueError("download ledger contains invalid received bytes")
        self.used = sum(amounts)
        connector = root / "github_connector_manifest.json"
        self.reserved_external_bytes = (
            read_json(connector).get("received_file_body_bytes", 0) if connector.exists() else 0
        )
        if type(self.reserved_external_bytes) is not int or self.reserved_external_bytes < 0:
            raise ValueError("invalid external download byte reservation")
        if len({x["path"] for x in self.log["files"]}) != len(self.log["files"]):
            raise ValueError("duplicate download manifest paths")
        self.log["cap_bytes"] = cap

    def fetch(self, url: str, relative: str, limit: int = 20_000_000) -> Path | None:
        if type(limit) is not int or limit <= 0:
            raise ValueError("download limit must be a positive integer")
        target = (self.root / relative).resolve()
        parsed_url = urlsplit(url)
        if (
            not target.is_relative_to(self.root)
            or parsed_url.scheme != "https"
            or not parsed_url.hostname
            or parsed_url.username is not None
            or parsed_url.password is not None
            or Path(relative).is_absolute()
            or "\\" in relative
            or any(part in {"", ".", ".."} for part in relative.split("/"))
        ):
            raise ValueError("only HTTPS URLs and paths inside output are accepted")
        old = next((x for x in self.log["files"] if x["path"] == relative), None)
        if old:
            if (
                old["url"] != url
                or not target.is_file()
                or sha256(target) != old["sha256"]
                or type(old.get("bytes")) is not int
                or old["bytes"] != target.stat().st_size
                or old["bytes"] <= 0
            ):
                raise ValueError(f"cached artifact identity mismatch: {relative}")
            return target
        budget = min(limit, self.cap - self.used - self.reserved_external_bytes)
        if budget <= 0:
            raise ValueError("download budget exhausted")
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_name(target.name + ".part")
        if tmp.exists() or tmp.is_symlink():
            raise ValueError("unaccounted partial download exists; inspect it before retrying")
        timeout = 900 if relative.endswith(".zip") else 180
        print(json.dumps({"starting": relative, "budget": budget}), flush=True)
        command = [
            "curl",
            "--fail",
            "--location",
            "--silent",
            "--show-error",
            "--proto",
            "=https",
            "--proto-redir",
            "=https",
            "--connect-timeout",
            "10",
            "--max-time",
            str(timeout),
            "--max-filesize",
            str(budget),
            "--output",
            str(tmp),
            "--write-out",
            "%{http_code} %{url_effective}",
            url,
        ]
        try:
            result = subprocess.run(command, capture_output=True, text=True, timeout=timeout + 5)
        except (subprocess.TimeoutExpired, OSError) as exc:
            # Even a killed curl's partial bytes consume the budget across restarts.
            result = subprocess.CompletedProcess(command, 124, "", str(exc))
        nbytes = tmp.stat().st_size if tmp.exists() else 0
        attempt = {
            "url": url,
            "path": relative,
            "utc": datetime.now(timezone.utc).isoformat(),
            "returncode": result.returncode,
            "response": result.stdout.strip(),
            "error": result.stderr.strip()[:2000],
            "body_bytes": nbytes,
        }
        self.log["attempts"].append(attempt)
        # Count received failed bodies as well as successful bodies toward the session cap.
        self.used += nbytes
        if result.returncode == 0 and 0 < nbytes <= budget:
            tmp.replace(target)
            entry = {
                "url": url,
                "path": relative,
                "bytes": nbytes,
                "sha256": sha256(target),
                "retrieved_utc": attempt["utc"],
                "response": attempt["response"],
            }
            self.log["files"].append(entry)
        else:
            tmp.unlink(missing_ok=True)
            target = None
        self.log["received_body_bytes_this_process_or_cached"] = self.used
        save_json(self.log_path, self.log)
        print(json.dumps({"path": relative, "ok": target is not None, "bytes": nbytes}), flush=True)
        return target


def acquire(root: Path) -> None:
    dl = Downloader(root)
    for name, url in METADATA.items():
        dl.fetch(url, "metadata/" + name, 2_000_000)
    commit_path = root / "metadata/wsb_commit.json"
    if commit_path.exists():
        commit = json.loads(commit_path.read_text())["sha"]
        tree_file = dl.fetch(
            f"https://api.github.com/repos/{WSB_REPO}/git/trees/{commit}?recursive=1",
            "metadata/wsb_tree.json",
            2_000_000,
        )
        tree = json.loads(tree_file.read_text())["tree"] if tree_file else []
        available = {x["path"] for x in tree if x["type"] == "blob"}
        selected = [p for p in WSB_FILES if p in available]
        selected += [
            p
            for p in sorted(available)
            if p.startswith("main/") and p.endswith(".py") and "/data/" not in p
        ]
        for path in dict.fromkeys(selected):
            dl.fetch(f"https://raw.githubusercontent.com/{WSB_REPO}/{commit}/{path}", "wsb/" + path)
    sample = root / "metadata/lobster_samples.html"
    if sample.exists():
        links = re.findall(
            r"""href=["']([^"']+\.zip)["']""", sample.read_text(errors="replace"), re.I
        )
        save_json(
            root / "lobster_available_archives.json",
            {"page": METADATA["lobster_samples.html"], "links": links},
        )
        chosen = next((u for u in links if "AAPL" in u and re.search(r"[_-]1\.zip$", u)), None)
        if chosen is None:
            chosen = next((u for u in links if re.search(r"[_-]1\.zip$", u)), None)
        if chosen:
            dl.fetch(urljoin(METADATA["lobster_samples.html"], chosen), "lobster/sample.zip")
    zenodo = root / "metadata/zenodo_11664235.json"
    if zenodo.exists():
        record = json.loads(zenodo.read_text())
        for f in record.get("files", []):
            if f["size"] <= dl.cap - dl.used - dl.reserved_external_bytes:
                archive = dl.fetch(f["links"]["self"], "zenodo/" + Path(f["key"]).name, f["size"])
                if archive and f.get("checksum", "").startswith("md5:"):
                    actual = hashlib.md5(archive.read_bytes()).hexdigest()
                    if actual != f["checksum"].split(":", 1)[1]:
                        raise ValueError("Zenodo publisher checksum mismatch")
    # Small reproducible fallback is useful even when the full release cannot be retrieved.
    connector_path = root / "github_connector_manifest.json"
    connector = json.loads(connector_path.read_text()) if connector_path.exists() else {"files": []}
    for name in MEME_SMALL_FILES:
        relative = "meme_github/" + name
        existing = next((x for x in connector["files"] if x["path"] == relative), None)
        if (
            existing
            and (root / relative).exists()
            and sha256(root / relative) == existing["sha256"]
        ):
            continue
        dl.fetch(
            f"https://raw.githubusercontent.com/{MEME_REPO}/{MEME_COMMIT}/" + quote(name),
            relative,
            100_000,
        )


def archive_inventory(path: Path) -> list[dict]:
    """Inspect members without executing code or extracting potentially unsafe paths."""
    with zipfile.ZipFile(path) as archive:
        result, seen = [], set()
        for entry in archive.infolist():
            p = Path(entry.filename)
            safe = (
                entry.filename not in seen
                and not p.is_absolute()
                and ".." not in p.parts
                and "\\" not in entry.filename
                and not (p.parts and ":" in p.parts[0])
                and not stat.S_ISLNK(entry.external_attr >> 16)
            )
            seen.add(entry.filename)
            result.append(
                {
                    "path": entry.filename,
                    "bytes": entry.file_size,
                    "compressed_bytes": entry.compress_size,
                    "safe_relative_path": safe,
                    "directory": entry.is_dir(),
                    "crc32": f"{entry.CRC:08x}",
                }
            )
        return result


def frame_profile(frame: pd.DataFrame) -> dict:
    result = {
        "rows": len(frame),
        "columns": list(frame.columns),
        "dtypes": {c: str(t) for c, t in frame.dtypes.items()},
        "missing": {c: int(v) for c, v in frame.isna().sum().items()},
        "duplicate_rows": int(frame.duplicated().sum()),
        "time_columns": {},
        "unit_status": "unknown unless separately documented in semantic_manifest.json",
        "data_role": "audit/development; not untouched final holdout",
    }
    for col in frame.columns:
        if any(k in col.lower() for k in ("date", "time", "created")):
            values = frame[col].dropna().astype(str)
            # Do not silently parse ambiguous European-style dates as US dates.
            fmt = (
                "%d/%m/%Y"
                if len(values) and values.str.fullmatch(r"\d{2}/\d{2}/\d{4}").all()
                else None
            )
            parsed = (
                pd.to_datetime(frame[col], errors="coerce", format=fmt)
                if not pd.api.types.is_numeric_dtype(frame[col])
                else None
            )
            if parsed is not None and parsed.notna().any():
                result["time_columns"][col] = {
                    "min": str(parsed.min()),
                    "max": str(parsed.max()),
                    "unparsed": int(parsed.isna().sum()),
                    "duplicates": int(parsed.duplicated().sum()),
                    "monotonic": bool(parsed.is_monotonic_increasing),
                    "median_distinct_observed_delta_seconds": float(
                        parsed.dropna()
                        .drop_duplicates()
                        .sort_values()
                        .diff()
                        .dt.total_seconds()
                        .median()
                    )
                    if parsed.nunique() > 1
                    else None,
                    "parser_format": fmt or "pandas ISO-like inference; inspect source semantics",
                    "timezone": "not inferred; inspect author processing code",
                }
    return result


def csv_profile(path: Path) -> dict:
    return frame_profile(pd.read_csv(path))


def extract_selected(
    archive_path: Path, destination: Path, max_bytes: int = 80_000_000
) -> list[dict]:
    """Extract only bounded text data/code for inspection; never execute archived code."""
    inventory = archive_inventory(archive_path)
    if any(not x["safe_relative_path"] for x in inventory):
        raise ValueError("unsafe ZIP member path or symlink")
    selected = [
        x
        for x in inventory
        if not x["directory"]
        and (x["path"].endswith((".csv", ".py", "README.md", "LICENSE", ".ipynb")))
    ]
    if sum(x["bytes"] for x in selected) > max_bytes:
        raise ValueError("selected uncompressed bytes exceed extraction cap")
    destination = destination.resolve()
    result = []
    with zipfile.ZipFile(archive_path) as archive:
        for item in selected:
            target = (destination / item["path"]).resolve()
            if not target.is_relative_to(destination):
                raise ValueError("unsafe extraction destination")
            body = archive.read(item["path"])  # ZIP CRC is checked on a complete read.
            if len(body) != item["bytes"]:
                raise ValueError("ZIP size mismatch")
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(body)
            result.append({**item, "sha256": hashlib.sha256(body).hexdigest()})
    return result


def graph_profile(path: Path, topology: bool = False) -> dict:
    frame = pd.read_csv(
        path,
        header=None,
        names=["source", "target", "weight"],
        dtype={"source": str, "target": str},
    )
    weight = pd.to_numeric(frame["weight"], errors="coerce")
    result = {
        "rows": len(frame),
        "columns": ["source", "target", "weight"],
        "nodes": len(set(frame.source.dropna()) | set(frame.target.dropna())),
        "self_loops": int((frame.source == frame.target).sum()),
        "duplicate_edges": int(frame.duplicated(["source", "target"]).sum()),
        "missing_cells": int(frame.isna().sum().sum()),
        "invalid_weights": int(weight.isna().sum()),
        "nonpositive_weights": int((weight <= 0).sum()),
        "weight_min": float(weight.min()) if weight.notna().any() else None,
        "weight_max": float(weight.max()) if weight.notna().any() else None,
        "weight_sum": float(weight.sum()),
        "node_id_type": "string; no numeric rounding",
        "sampling": "observed daily retweet largest weakly connected component; incomplete population",
        "calendar_date_status": "unverified index-to-date mapping; do not infer from file index",
    }
    if topology:
        graph = nx.from_pandas_edgelist(
            frame, "source", "target", "weight", create_using=nx.DiGraph
        )
        result["topology"] = {
            "directed_edges": graph.number_of_edges(),
            "weak_components": nx.number_weakly_connected_components(graph),
            "largest_weak_component_nodes": max(
                map(len, nx.weakly_connected_components(graph)), default=0
            ),
            "reciprocity": nx.reciprocity(graph) if graph.number_of_edges() else None,
            "degree_quantiles": {
                side: {
                    str(q): float(v)
                    for q, v in pd.Series([d for _, d in values], dtype=float)
                    .quantile([0, 0.25, 0.5, 0.75, 0.9, 0.99, 1])
                    .items()
                }
                for side, values in {"in": graph.in_degree(), "out": graph.out_degree()}.items()
            },
            "bias": "provided LCC omits isolates/small components and outside-query users; node count is not society population or harmful-share denominator",
        }
    return result


def chronological_split(times: pd.Series, embargo: pd.Timedelta) -> dict:
    """Keep equal timestamps together and purge both sides around split points."""
    if not isinstance(times, pd.Series) or pd.api.types.is_numeric_dtype(times):
        raise ValueError("times must be an explicit datetime/text Series, not numeric row IDs")
    if not isinstance(embargo, pd.Timedelta):
        raise ValueError("embargo must be an explicit pandas Timedelta with units")
    ts = pd.to_datetime(times, errors="raise")
    if ts.isna().any() or len(ts) < 10 or pd.isna(embargo) or embargo < pd.Timedelta(0):
        raise ValueError("need >=10 valid observations and nonnegative embargo")
    unique = sorted(ts.unique())
    if len(unique) < 10:
        raise ValueError("need >=10 distinct timestamps")
    b1, b2 = (
        pd.Timestamp(unique[int(0.6 * len(unique))]),
        pd.Timestamp(unique[int(0.8 * len(unique))]),
    )
    masks = {
        "train": ts < b1 - embargo,
        "validation": (ts > b1 + embargo) & (ts < b2 - embargo),
        "test": ts > b2 + embargo,
    }
    if any(not mask.any() for mask in masks.values()):
        raise ValueError("embargo leaves an empty development partition")
    return {
        "boundaries": [b1.isoformat(), b2.isoformat()],
        "embargo": str(embargo),
        "counts": {k: int(v.sum()) for k, v in masks.items()},
        "indices": {
            k: [int(i) for i in range(len(ts)) if mask.iloc[i]] for k, mask in masks.items()
        },
        "data_role": "audit/development partitions only; all observations already inspected",
        "caveat": "candidate only; fit transforms on development-train; this is neither untouched final holdout nor independent external validation",
    }


def write_report(root: Path, result: dict) -> None:
    """Render only observed audit facts; all scientific limitations stay explicit."""
    lines = [
        "# 第一阶段实际数据审计",
        "",
        "结论：科学验收未通过。全部数据是 audit/development；本报告没有最终未查看留出集。",
        "",
        f"已核验 {len(result['integrity'])} 个下载文件的 SHA256。主下载记录累计接收 {result['download_body_bytes_including_failed_attempts']:,} 字节（包含失败的部分下载）。GitHub connector 的独立小样本字节另记于其 manifest。上限为 150,000,000 字节；失败不等于取得文件。",
        "",
        "## 实际表格",
        "",
        "行数是各物理文件的行数；相同表从 GitHub 与发布包取得时不能视为两份独立样本。",
        "",
        "|文件|行数|字段数|缺失单元|完整重复行|日期覆盖|",
        "|---|---:|---:|---:|---:|---|",
    ]
    for path, profile in result["csv"].items():
        dates = (
            "; ".join(f"{k}: {v['min']}—{v['max']}" for k, v in profile["time_columns"].items())
            or "未提供/未核实"
        )
        lines.append(
            f"|{path}|{profile['rows']}|{len(profile['columns'])}|{sum(profile['missing'].values())}|{profile['duplicate_rows']}|{dates}|"
        )
    lines += ["", "## 真实市场事件与转发网络", ""]
    if result["requested_but_missing"]:
        lines += [
            "有下载尝试但未取得的文件："
            + ", ".join(f"`{p}`" for p in result["requested_but_missing"])
            + "。缺失文件未计入任何统计。",
            "",
        ]
    for path, item in result["lobster"].items():
        if isinstance(item, dict) and "rows" in item:
            lines.append(
                f"- LOBSTER `{path}`：{item['rows']:,} 行、{item['columns']} 列、缺失 {item['missing_cells']}、完整重复行 {item['duplicate_rows']}。"
            )
    for path, item in result["github_sample_graphs"].items():
        topology = item["topology"]
        lines.append(
            f"- `{path}`：{item['nodes']} 节点、{topology['directed_edges']} 有向边、权重合计 {item['weight_sum']:g}；互惠率 {topology['reciprocity']}。入出度分位数见 audit.json。"
        )
    lines += [
        "",
        "LOBSTER 以事件时间采样；message row k 对应事件后的 book row k，重复时间/盘口不能盲目删除。time 为当日午夜后秒数、size 为股数、price 为美元×10,000、direction 为挂单方。订单 ID 不是用户 ID。只有 AAPL 2012-06-21 一级盘口，无法代表 GME 社会机制。",
        "",
        "转发图由原作者指向转发者，边权为重复转发次数；只保留最大弱连通分量，不是完整关注/曝光网络。ID 按字符串处理。孤立点、小分量和检索外用户缺失，节点数不能作 harmful ratio 的人口分母。",
        "",
        f"Zenodo 精确版本状态：`{result['zenodo'].get('archive_status', 'metadata unavailable')}`，版本 DOI 为 `10.5281/zenodo.14990932`。",
    ]
    if result["zenodo"].get("archive_status") == "downloaded_verified":
        lines += [
            f"压缩包 {result['zenodo']['bytes']:,} 字节；SHA256 `{result['zenodo']['sha256']}`；发布方 MD5 `{result['zenodo']['publisher_md5']}`。安全提取并检查 {len(result['zenodo']['graphs'])} 份真实边表；{len(result['zenodo']['tweet_id_files'])} 份 tweet ID 列表只在 archive inventory 中登记。"
        ]
    lines += [
        "",
        "## 对齐、泄漏与权限",
        "",
        "WSB 的 GME_all_signals 是 313 行聚合信号，日期和小时均可核验；缺少的小时不补造，列名不作为价格/数量复权基准的证据。CCM/DCCA 输入没有日期且含负值，不能按行号补日历。股票对 Jaccard 不是人际边，截图 OCR 不是核验后的交易流水。",
        "",
        "meme-stocks README 说明文件为第 d 天，但发布的生成代码每轮两次增加 flag；在查明连续文件序号与日期映射前不做网络与行情的日级拼接。推文 ID 不等于文本/情绪/人格标签。",
        "",
        "开发切分示例按完整日期分组，并提供 embargo；其边界/索引在 audit.json。1 天只演示机制，须按特征回看、标签预测和网络构造期确定真实间隔。作者整段均值归一化不得直接复用为预测转换。任何已查看样本不能重新命名 untouched holdout；同次 GME 冲击跨股票也不自动成为独立事件。",
        "",
        "WSB 代码和 Zenodo 软件记录标 MIT，第三方 Twitter/Reddit/Yahoo 数据的复用权限仍为 unknown；LOBSTER 样本的再分发许可也未确认。公开读取不自动代表开放再利用。",
        "",
        "## 未满足的核心证据",
        "",
        "完整人群/社交采样框、真实曝光—账户交易联结、经独立核验的 harmful 身份及比例分母、未查看的独立事件验收数据，以及相关数据复用许可仍缺失。不能将情绪、转发或 GME 参与定义成恶意标签。",
        "",
        "来源：[LOBSTER 样本](https://php.lobsterdata.com/info/DataSamples.php)、[官方格式](https://php.lobsterdata.com/info/DataStructure.php)、[WSBCausality 固定版本](https://github.com/RiegelGestr/WSBCausality/tree/67d0942481b9cbdf16fa62135e9b989fafbe9557)、[Zenodo v1.1](https://doi.org/10.5281/zenodo.14990932)、[meme-stocks 固定版本](https://github.com/danielverd/meme-stocks/tree/91c5e121bd1a8d53d1f14aa8225c367a81aa05d6)。",
    ]
    (root / "audit_report.md").write_text("\n".join(lines) + "\n")


def audit(root: Path) -> dict:
    root = Path(root).resolve()
    manifest = read_json(root / "download_manifest.json")
    if (
        not isinstance(manifest, dict)
        or not isinstance(manifest.get("files"), list)
        or not manifest["files"]
    ):
        raise ValueError(
            "data audit requires a nonempty artifact manifest; empty integrity is not success"
        )
    attempts = manifest.get("attempts", [])
    if not isinstance(attempts, list) or any(
        not isinstance(x, dict) or type(x.get("body_bytes")) is not int or x["body_bytes"] < 0
        for x in attempts
    ):
        raise ValueError("invalid download attempt ledger")
    verified_paths = set()

    def verify(entry):
        if (
            not isinstance(entry, dict)
            or not isinstance(entry.get("sha256"), str)
            or re.fullmatch(r"[0-9a-f]{64}", entry["sha256"]) is None
        ):
            raise ValueError("invalid artifact descriptor SHA256")
        path = contained_artifact(root, entry.get("path"))
        if path in verified_paths:
            raise ValueError("duplicate or aliased artifact manifest paths")
        size = path.stat().st_size
        if (
            size <= 0
            or ("bytes" in entry and (type(entry["bytes"]) is not int or entry["bytes"] != size))
            or sha256(path) != entry["sha256"]
        ):
            raise ValueError(f"integrity failure: {entry['path']}")
        verified_paths.add(path)
        return path

    def require_verified(path):
        if path.resolve() not in verified_paths:
            raise ValueError(f"unlisted audit input has no verified manifest identity: {path.name}")

    result = {
        "schema_version": 2,
        "integrity": [],
        "csv": {},
        "lobster": {},
        "zenodo": {},
        "github_sample_graphs": {},
        "gate": "not_passed_for_human_social_market_validation",
        "data_role": "all inspected files are audit/development; no untouched final holdout exists in this audit",
        "download_body_bytes_including_failed_attempts": sum(x["body_bytes"] for x in attempts),
        "missing_evidence": [
            "complete user-level social graph",
            "actual message exposure linked to trades",
            "validated harmful identities and population denominator",
            "independent episodes",
            "verified data reuse licenses for every source",
        ],
    }
    downloaded_paths = {x.get("path") for x in manifest["files"] if isinstance(x, dict)}
    result["requested_but_missing"] = sorted({x["path"] for x in attempts} - downloaded_paths)
    for entry in manifest["files"]:
        path = verify(entry)
        result["integrity"].append({"path": entry["path"], "ok": True})
        if path.name.endswith("edgelist.csv"):
            result["github_sample_graphs"][entry["path"]] = graph_profile(path, topology=True)
        elif path.suffix == ".csv":
            result["csv"][entry["path"]] = csv_profile(path)
    connector_path = root / "github_connector_manifest.json"
    if connector_path.exists():
        connector = read_json(connector_path)
        if not isinstance(connector, dict) or not isinstance(connector.get("files"), list):
            raise ValueError("invalid connector artifact manifest")
        for entry in connector["files"]:
            path = verify(entry)
            result["integrity"].append({"path": entry["path"], "ok": True})
            if path.name.endswith("edgelist.csv"):
                result["github_sample_graphs"][entry["path"]] = graph_profile(path, topology=True)
            elif path.suffix == ".csv":
                result["csv"][entry["path"]] = csv_profile(path)
        result["github_connector_file_body_bytes"] = sum(
            (root / x["path"]).stat().st_size for x in connector["files"]
        )
        for entry in connector.get("metadata_files", []):
            verify(entry)
            result["integrity"].append({"path": entry["path"], "ok": True})
    archive = root / "lobster/sample.zip"
    if archive.exists():
        require_verified(archive)
        inventory = archive_inventory(archive)
        if (
            any(not x["safe_relative_path"] for x in inventory)
            or sum(x["bytes"] for x in inventory) > 80_000_000
        ):
            raise ValueError("unsafe or oversized LOBSTER ZIP")
        with zipfile.ZipFile(archive) as z:
            result["lobster"]["archive_members"] = [
                {"path": i.filename, "bytes": i.file_size} for i in z.infolist()
            ]
            for name in z.namelist():
                if not name.endswith(".csv"):
                    continue
                with z.open(name) as f:
                    frame = pd.read_csv(f, header=None)
                item = {
                    "rows": len(frame),
                    "columns": len(frame.columns),
                    "missing_cells": int(frame.isna().sum().sum()),
                    "duplicate_rows": int(frame.duplicated().sum()),
                }
                if "message" in name:
                    item.update(
                        {
                            "seconds_after_midnight_min": float(frame[0].min()),
                            "seconds_after_midnight_max": float(frame[0].max()),
                            "negative_time_steps": int((frame[0].diff() < 0).sum()),
                            "duplicate_timestamps": int(frame[0].duplicated().sum()),
                            "event_counts": {
                                str(k): int(v) for k, v in frame[1].value_counts().items()
                            },
                            "units": {
                                "time": "seconds after midnight on filename date",
                                "size": "shares",
                                "price": "USD times 10000",
                                "direction": "resting order side; not aggressor side",
                            },
                        }
                    )
                result["lobster"][name] = item
        result["lobster"]["interpretation"] = {
            "sampling": "event-time; top one price level; one AAPL day 2012-06-21",
            "alignment": "message row k caused orderbook transition k-1 to k; book row k is post-event",
            "order_id_is_person": False,
            "time_zone": "not asserted from file alone",
            "license": "unknown: public sample download is not an explicit data redistribution license",
            "allowed_use": "format/event diagnostics; cannot calibrate GME 2021 or social-human mechanisms",
        }
    zenodo_meta = root / "metadata/zenodo_11664235.json"
    if zenodo_meta.exists():
        require_verified(zenodo_meta)
        meta = read_json(zenodo_meta)
        result["zenodo"]["record"] = {
            "id": meta["id"],
            "doi": meta.get("doi"),
            "version": meta["metadata"].get("version"),
            "publisher_license": meta["metadata"].get("license"),
            "data_rights_caveat": "software MIT record does not establish third-party Twitter/Yahoo data rights",
        }
        for file in meta.get("files", []):
            zp = root / "zenodo" / Path(file["key"]).name
            if not zp.exists():
                result["zenodo"]["archive_status"] = (
                    "not_downloaded; metadata is not evidence of locally available data"
                )
                continue
            require_verified(zp)
            md5 = hashlib.md5(zp.read_bytes()).hexdigest()
            if "md5:" + md5 != file["checksum"]:
                raise ValueError("Zenodo archive publisher MD5 mismatch")
            result["zenodo"].update(
                {
                    "archive_status": "downloaded_verified",
                    "sha256": sha256(zp),
                    "publisher_md5": md5,
                    "bytes": zp.stat().st_size,
                }
            )
            extracted = extract_selected(zp, root / "zenodo/selected")
            save_json(
                root / "zenodo/extracted_manifest.json",
                {"archive_sha256": sha256(zp), "files": extracted},
            )
            result["zenodo"]["graphs"] = {}
            edges = [x for x in extracted if x["path"].endswith("edgelist.csv")]
            largest_graph = max(edges, key=lambda x: x["bytes"])["path"] if edges else None
            result["zenodo"]["topology_sample_selection"] = (
                "largest uncompressed edge-list member; audit diagnostic only, not representative calibration target"
            )
            for member in extracted:
                p = root / "zenodo/selected" / member["path"]
                rel = str(p.relative_to(root))
                if p.name.endswith("edgelist.csv"):
                    result["zenodo"]["graphs"][rel] = graph_profile(
                        p, topology=(member["path"] == largest_graph)
                    )
                elif p.suffix == ".csv":
                    result["csv"][rel] = csv_profile(p)
            inventory = archive_inventory(zp)
            result["zenodo"]["tweet_id_files"] = [
                x for x in inventory if x["path"].endswith("tweet-ids.txt")
            ]
            result["zenodo"]["graph_interpretation"] = {
                "edge": "original author -> retweeter; repeated retweets counted as weight",
                "selection": "largest weakly connected component of available retweets each day; not complete social/exposure network",
                "date_mapping": "README describes d-th day, but published generation script increments flag twice; require author clarification before date-aligned network-market analysis",
                "tweet_ids": "identifiers only, not hydrated text/emotion/personality or financial behavior labels",
                "harmful_labels": "absent; retweeting, GME participation, sentiment are not maliciousness labels",
            }
    gme = root / "wsb/main/data/GME_all_signals.csv"
    if gme.exists():
        require_verified(gme)
        frame = pd.read_csv(gme)
        times = pd.to_datetime(frame.date, format="%Y-%m-%d") + pd.to_timedelta(
            frame.hour, unit="h"
        )
        result["csv"][str(gme.relative_to(root))]["date_hour"] = {
            "min": str(times.min()),
            "max": str(times.max()),
            "unique_days": int(frame.date.nunique()),
            "hours_observed": sorted(int(x) for x in frame.hour.unique()),
            "duplicate_keys": int(frame.duplicated(["date", "hour"]).sum()),
            "monotonic": bool(times.is_monotonic_increasing),
            "timezone": "not established",
            "full_regular_grid_assumed": False,
        }
        # Keep all intraday observations from the same date together; not a final holdout.
        result["development_split_candidate"] = chronological_split(
            pd.to_datetime(frame.date), pd.Timedelta(days=1)
        )
        result["development_split_candidate"]["embargo_status"] = (
            "illustrative only; must cover actual feature/label horizons before modeling"
        )
    result["semantic_manifest"] = {
        "wsb_gme_all_signals": {
            "type": "processed aggregate social/market table",
            "units": "volume/price basis and social count preprocessing not fully verified",
            "source_code_evidence": "wsb/main/fig_1_a.py aggregates by date and scales full-series means; never reuse full-series fitted transforms for prediction",
            "individual_behavior_or_harmful_labels": False,
        },
        "wsb_input_ccm_dcca": {
            "type": "preprocessed series; no timestamps",
            "negative_values_present": True,
            "time_alignment": "unknown; row order is insufficient to reconstruct calendar",
            "units": "not raw counts/shares/USD",
        },
        "wsb_overlap": {
            "type": "stock-pair aggregate Jaccard/overlap and counts",
            "user_user_edges": False,
        },
        "wsb_screenshot_ocr": {
            "type": "heuristically extracted screenshot amounts, when downloaded",
            "verified_person_level_transactions": False,
        },
        "meme_retweet_edgelist": {
            "columns": ["source", "target", "weight"],
            "id_type": "string",
            "source": "original author",
            "target": "retweeter",
            "weight_unit": "observed retweet count",
            "sample": "daily largest weakly connected component",
            "date_mapping": "unverified; generation-code inconsistency",
        },
        "meme_ohlcv": {
            "columns": ["Date", "Open", "High", "Low", "Close", "Adj Close", "Volume"],
            "sample": "daily provider historical data; 145 observations 2021-01-04 through 2021-07-30",
            "units": "nominal US-stock dollar prices/share volumes; adjustment convention/version and timezone not independently verified",
        },
        "licensing": {
            "wsb_repository_code": "MIT",
            "wsb_third_party_data_reuse": "unknown",
            "lobster_sample_data_reuse": "unknown",
            "zenodo_software_record": "MIT",
            "zenodo_twitter_yahoo_data_reuse": "unknown",
        },
        "leakage_policy": "all currently inspected material is development; freeze transformations/tolerances before collecting independent dates/assets; shared GME event across stocks is not independent external validation",
    }
    if (
        not any(x["rows"] > 0 for x in result["csv"].values())
        and not result["lobster"]
        and not result["github_sample_graphs"]
    ):
        raise ValueError(
            "no nonempty supported empirical data was audited; metadata alone is not data availability"
        )
    result["integrity_passed"] = bool(result["integrity"]) and all(
        x["ok"] for x in result["integrity"]
    )
    result["formal_experiments_authorized"] = False
    result["archives"] = {
        str(p.relative_to(root)): archive_inventory(p)
        for p in sorted(verified_paths)
        if p.suffix == ".zip"
    }
    if any(
        not member["safe_relative_path"]
        for members in result["archives"].values()
        for member in members
    ):
        raise ValueError("unsafe or duplicate members in a verified archive")
    save_json(root / "semantic_manifest.json", result["semantic_manifest"])
    save_json(root / "audit.json", result)
    write_report(root, result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["fetch", "audit"])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "fetch":
        acquire(args.out)
    else:
        result = audit(args.out)
        print(json.dumps({"csv_files": len(result["csv"]), "gate": result["gate"]}))


if __name__ == "__main__":
    main()
