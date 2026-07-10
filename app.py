from __future__ import annotations

import gzip
import html
import io
import json
import time
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Optional
from urllib.parse import urlparse

import matplotlib.pyplot as plt
from matplotlib import cm, colors
import pandas as pd
import requests
import streamlit as st
import streamlit.components.v1 as components
from neo4j import GraphDatabase
from pyvis.network import Network

st.set_page_config(
    page_title="DADS7201 Network Analysis | HW1 + HW2",
    page_icon="🕸️",
    layout="wide",
)

# ============================================================
# Global style
# ============================================================
st.markdown(
    """
    <style>
    .block-container {padding-top: 2rem; padding-bottom: 2rem;}
    .note-box {background: #0f172a; border: 1px solid #334155; border-radius: 12px; padding: 14px 18px; margin: 8px 0 14px 0;}
    .legend-chip {display:inline-block; padding:3px 8px; border-radius:999px; margin:2px 4px 2px 0; font-size:12px;}
    </style>
    """,
    unsafe_allow_html=True,
)

# ============================================================
# HW1: SET50 shareholder network
# ============================================================
DATA_DIR = Path(__file__).parent / "data"
SET50_CSV = DATA_DIR / "set50_constituents_h1_2026.csv"
SET50_SOURCE_PDF = "https://media.set.or.th/set/Documents/2025/Dec/SET50_100_H1_2026.pdf"
SET_CONSTITUENTS_PAGE = "https://www.set.or.th/th/market/information/securities-list/constituents-list-set50-set100"
SHAREHOLDER_API = "https://www.set.or.th/api/set/stock/{symbol}/shareholder?lang=th"
SHAREHOLDER_PAGE = "https://www.set.or.th/th/market/product/stock/quote/{symbol}/major-shareholders"

SECTOR_COLOR = {
    "Information & Communication Technology": "#6C63FF",
    "Transportation & Logistics": "#00A6A6",
    "Property Development": "#F77F00",
    "Energy & Utilities": "#2A9D8F",
    "Banking": "#264653",
    "Health Care Services": "#E76F51",
    "Commerce": "#8AB17D",
    "Food & Beverage": "#BC6C25",
    "Electronic Components": "#8338EC",
    "Tourism & Leisure": "#FF006E",
    "Petrochemicals & Chemicals": "#457B9D",
    "Finance & Securities": "#118AB2",
    "Construction Materials": "#7F5539",
    "Packaging": "#606C38",
    "Insurance": "#3A86FF",
}
COMPANY_COLOR_DEFAULT = "#4C78A8"
STAKEHOLDER_COLOR = "#F2C14E"
EDGE_COLOR = "#999999"


def normalize_number(value):
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return value
    text = str(value).replace(",", "").strip()
    if text in {"", "-", "nan", "None"}:
        return None
    try:
        if "." in text:
            return float(text)
        return int(text)
    except ValueError:
        return None


@st.cache_data(ttl=60 * 60, show_spinner=False)
def load_set50_constituents() -> pd.DataFrame:
    return pd.read_csv(SET50_CSV)


def make_set_session() -> requests.Session:
    session = requests.Session()
    session.headers.update(
        {
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"
            ),
            "Accept": "application/json, text/plain, */*",
            "Accept-Language": "th-TH,th;q=0.9,en-US;q=0.8,en;q=0.7",
            "Origin": "https://www.set.or.th",
            "Connection": "keep-alive",
        }
    )
    try:
        session.get("https://www.set.or.th/th/home", timeout=15)
    except Exception:
        pass
    return session


def get_first_existing(dct, keys, default=None):
    for key in keys:
        if isinstance(dct, dict) and key in dct and dct[key] not in [None, ""]:
            return dct[key]
    return default


def parse_shareholder_json(symbol: str, company_row: dict, payload: dict, top_n: int) -> pd.DataFrame:
    major = payload.get("majorShareholders") or payload.get("major_shareholders") or []
    rows = []
    for item in major[:top_n]:
        rank = get_first_existing(item, ["sequence", "rank", "no", "order"])
        name = get_first_existing(item, ["name", "shareholderName", "shareholder_name"])
        shares = get_first_existing(item, ["numberOfShare", "number_of_share", "numberOfShares", "shares"])
        percent = get_first_existing(item, ["percentOfShare", "percent_of_share", "percent", "percentShare"])
        nationality = get_first_existing(item, ["nationality", "holderNationality"], "")
        is_nvdr = get_first_existing(item, ["isThaiNvdr", "is_thai_nvdr"], False)
        if not name:
            continue
        rows.append(
            {
                "symbol": symbol,
                "company_name": company_row["company_name"],
                "sector": company_row["sector"],
                "stakeholder_rank": int(rank) if normalize_number(rank) is not None else None,
                "stakeholder_name": str(name).strip(),
                "shares": normalize_number(shares),
                "percent_share": normalize_number(percent),
                "nationality": nationality,
                "is_thai_nvdr": bool(is_nvdr),
                "book_close_date": payload.get("bookCloseDate") or payload.get("book_close_date"),
                "source_url": SHAREHOLDER_PAGE.format(symbol=symbol),
                "fetched_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            }
        )
    return pd.DataFrame(rows)


def fetch_one_symbol(session: requests.Session, company_row: dict, top_n: int) -> tuple[pd.DataFrame, str | None]:
    symbol = str(company_row["symbol"]).upper().strip()
    page_url = SHAREHOLDER_PAGE.format(symbol=symbol)
    api_url = SHAREHOLDER_API.format(symbol=symbol)
    headers = {"Referer": page_url, "Accept": "application/json, text/plain, */*"}
    try:
        session.get(page_url, headers=headers, timeout=20)
        response = session.get(api_url, headers=headers, timeout=25)
        response.raise_for_status()
        payload = response.json()
        df = parse_shareholder_json(symbol, company_row, payload, top_n)
        if df.empty:
            return df, f"{symbol}: ไม่พบรายชื่อผู้ถือหุ้นใน response จาก SET"
        return df, None
    except json.JSONDecodeError:
        return pd.DataFrame(), f"{symbol}: SET ส่งข้อมูลกลับมาไม่ใช่ JSON"
    except requests.HTTPError as exc:
        status = getattr(exc.response, "status_code", "")
        return pd.DataFrame(), f"{symbol}: HTTP {status} จาก SET"
    except requests.RequestException as exc:
        return pd.DataFrame(), f"{symbol}: เชื่อมต่อ SET ไม่สำเร็จ ({exc.__class__.__name__})"
    except Exception as exc:
        return pd.DataFrame(), f"{symbol}: {exc.__class__.__name__}: {exc}"


@st.cache_data(ttl=60 * 60, show_spinner=False)
def fetch_shareholders_for_symbols(symbols: tuple[str, ...], top_n: int, delay_sec: float) -> tuple[pd.DataFrame, list[str]]:
    set50 = load_set50_constituents()
    selected = set50[set50["symbol"].isin(symbols)].copy()
    session = make_set_session()
    all_rows = []
    errors = []
    for _, row in selected.iterrows():
        df, error = fetch_one_symbol(session, row.to_dict(), top_n)
        if not df.empty:
            all_rows.append(df)
        if error:
            errors.append(error)
        time.sleep(delay_sec)
    result = pd.concat(all_rows, ignore_index=True) if all_rows else pd.DataFrame()
    return result, errors


def build_set50_network_html(df: pd.DataFrame, physics: bool = True) -> str:
    net = Network(height="720px", width="100%", bgcolor="#FFFFFF", font_color="#222222", directed=False)
    net.barnes_hut(gravity=-18000, central_gravity=0.18, spring_length=160, spring_strength=0.03)
    net.toggle_physics(physics)
    company_df = df[["symbol", "company_name", "sector"]].drop_duplicates()
    for _, row in company_df.iterrows():
        symbol = row["symbol"]
        sector = row["sector"]
        company_name = row["company_name"]
        connected = len(df[df["symbol"] == symbol])
        net.add_node(
            f"company::{symbol}",
            label=symbol,
            title=f"{symbol}<br>{company_name}<br>Sector: {sector}",
            group="บริษัท SET50",
            color=SECTOR_COLOR.get(sector, COMPANY_COLOR_DEFAULT),
            size=18 + connected * 2,
            shape="dot",
        )
    stakeholder_df = df.groupby("stakeholder_name", dropna=False).agg(
        total_percent=("percent_share", "sum"), connected_companies=("symbol", "nunique")
    ).reset_index()
    for _, row in stakeholder_df.iterrows():
        name = row["stakeholder_name"]
        connected = int(row["connected_companies"])
        total_percent = row["total_percent"] if pd.notna(row["total_percent"]) else 0
        net.add_node(
            f"stakeholder::{name}",
            label=name[:34] + ("..." if len(name) > 34 else ""),
            title=f"{name}<br>เชื่อมกับบริษัท {connected} แห่ง<br>ผลรวม % หุ้นในกราฟ: {total_percent:.2f}%",
            group="ผู้ถือหุ้นใหญ่",
            color=STAKEHOLDER_COLOR,
            size=14 + min(connected, 10) * 2,
            shape="dot",
        )
    for _, row in df.iterrows():
        symbol = row["symbol"]
        name = row["stakeholder_name"]
        percent = row["percent_share"] if pd.notna(row["percent_share"]) else 0
        shares = row["shares"] if pd.notna(row["shares"]) else 0
        rank = row["stakeholder_rank"] if pd.notna(row["stakeholder_rank"]) else "-"
        title = f"{symbol} → {name}<br>อันดับผู้ถือหุ้น: {rank}<br>จำนวนหุ้น: {shares:,.0f}<br>% หุ้น: {percent:.2f}%"
        width = max(1, min(12, percent / 4 if percent else 1))
        net.add_edge(f"company::{symbol}", f"stakeholder::{name}", value=max(percent, 0.2), width=width, title=title, color=EDGE_COLOR)
    net.set_options(
        """
        const options = {
          "nodes": {"borderWidth": 1, "font": {"size": 16, "face": "Tahoma"}},
          "edges": {"smooth": {"type": "continuous"}, "font": {"size": 12, "face": "Tahoma"}},
          "interaction": {"hover": true, "tooltipDelay": 80, "navigationButtons": true, "keyboard": true},
          "physics": {"enabled": true, "stabilization": {"iterations": 200}}
        }
        """
    )
    legend = """
    <div style="position:absolute;top:12px;left:12px;z-index:99;background:rgba(255,255,255,.92);color:#111;padding:10px;border-radius:10px;font-family:Tahoma;font-size:13px;border:1px solid #d1d5db;">
      <b>Legend</b><br>
      <span style="color:#4C78A8">●</span> Company node: SET50 company, color by sector<br>
      <span style="color:#F2C14E">●</span> Stakeholder node: major shareholder<br>
      Edge width: shareholding percentage
    </div>
    """
    return net.generate_html(notebook=False).replace("<body>", "<body>" + legend)


def to_csv_bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode("utf-8-sig")


# ============================================================
# HW2: Memetracker + Neo4j GDS
# ============================================================
SNAP_BASE_URL = "https://snap.stanford.edu/data/bigdata/memetracker9"
SNAP_PAGE = "https://snap.stanford.edu/data/memetracker9.html"
SNAP_FILES = {
    "Aug 2008": "quotes_2008-08.txt.gz",
    "Sep 2008": "quotes_2008-09.txt.gz",
    "Oct 2008": "quotes_2008-10.txt.gz",
    "Nov 2008": "quotes_2008-11.txt.gz",
    "Dec 2008": "quotes_2008-12.txt.gz",
    "Jan 2009": "quotes_2009-01.txt.gz",
    "Feb 2009": "quotes_2009-02.txt.gz",
    "Mar 2009": "quotes_2009-03.txt.gz",
    "Apr 2009 (โจทย์อาจารย์)": "quotes_2009-04.txt.gz",
}
GRAPH_DIRECTED = "memetrackerDomainDirected"
GRAPH_UNDIRECTED = "memetrackerDomainUndirected"


@dataclass
class Neo4jConfig:
    uri: str
    username: str
    password: str
    database: str


def get_driver(cfg: Neo4jConfig):
    return GraphDatabase.driver(cfg.uri, auth=(cfg.username, cfg.password))


def run_cypher(driver, database: str, query: str, **params) -> list[dict]:
    with driver.session(database=database) as session:
        result = session.run(query, **params)
        return [dict(record) for record in result]


def strip_www(domain: str) -> str:
    domain = domain.lower().strip().split(":")[0]
    if domain.startswith("www."):
        domain = domain[4:]
    return domain


def get_domain(url: str) -> Optional[str]:
    if not url:
        return None
    url = url.strip()
    if not url:
        return None
    if "://" not in url:
        url = "http://" + url
    try:
        parsed = urlparse(url)
        netloc = strip_www(parsed.netloc)
        if not netloc or "." not in netloc:
            return None
        return netloc
    except Exception:
        return None


def extract_value(line: str) -> tuple[str, str]:
    line = line.rstrip("\n\r")
    if not line:
        return "", ""
    return line[0], line[1:].strip()


def is_url(source: str) -> bool:
    return str(source).lower().startswith(("http://", "https://"))


def snap_url(filename: str) -> str:
    return f"{SNAP_BASE_URL}/{filename}"


@contextmanager
def open_text_maybe_gzip(source: str):
    source = str(source).strip()
    if is_url(source):
        with requests.get(source, stream=True, timeout=(20, 120)) as response:
            response.raise_for_status()
            if source.lower().endswith(".gz"):
                with gzip.GzipFile(fileobj=response.raw) as gz:
                    with io.TextIOWrapper(gz, encoding="utf-8", errors="replace") as text:
                        yield text
            else:
                with io.TextIOWrapper(response.raw, encoding="utf-8", errors="replace") as text:
                    yield text
    else:
        if source.lower().endswith(".gz"):
            with gzip.open(source, "rt", encoding="utf-8", errors="replace") as f:
                yield f
        else:
            with open(source, "rt", encoding="utf-8", errors="replace") as f:
                yield f


def parse_memetracker_domain_edges(file_path: str, max_documents: int, max_edges_kept: int, progress_callback=None) -> tuple[pd.DataFrame, dict]:
    edge_counter: Counter[tuple[str, str]] = Counter()
    doc_count = 0
    link_count = 0
    skipped_links = 0
    current_source: Optional[str] = None
    current_links: list[str] = []

    def flush_doc():
        nonlocal link_count, skipped_links, current_source, current_links, edge_counter
        if not current_source:
            current_links = []
            return
        for target in current_links:
            if not target or target == current_source:
                skipped_links += 1
                continue
            edge_counter[(current_source, target)] += 1
            link_count += 1
        current_links = []
        if len(edge_counter) > max_edges_kept * 2:
            edge_counter = Counter(dict(edge_counter.most_common(max_edges_kept)))

    start = time.time()
    with open_text_maybe_gzip(file_path) as f:
        for line_no, line in enumerate(f, start=1):
            prefix, value = extract_value(line)
            if prefix == "P":
                if doc_count > 0:
                    flush_doc()
                doc_count += 1
                current_source = get_domain(value)
                current_links = []
                if progress_callback and doc_count % 5000 == 0:
                    progress_callback(doc_count, len(edge_counter), link_count)
                if max_documents and doc_count > max_documents:
                    break
            elif prefix == "L":
                target = get_domain(value)
                if target:
                    current_links.append(target)
    flush_doc()
    edge_counter = Counter(dict(edge_counter.most_common(max_edges_kept)))
    rows = [{"source": s, "target": t, "weight": int(w)} for (s, t), w in edge_counter.items()]
    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values("weight", ascending=False).reset_index(drop=True)
    stats = {
        "documents_scanned": max(0, min(doc_count, max_documents) if max_documents else doc_count),
        "unique_edges": len(df),
        "total_links_used": int(link_count),
        "skipped_links": int(skipped_links),
        "runtime_sec": round(time.time() - start, 2),
    }
    return df, stats


def sanitize_numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce").fillna(0)


def metric_bar_svg(df: pd.DataFrame, metric_col: str, title: str, top_n: int = 15) -> bytes:
    plot_df = df[["node", metric_col]].copy()
    plot_df[metric_col] = sanitize_numeric(plot_df[metric_col])
    plot_df = plot_df.sort_values(metric_col, ascending=False).head(top_n).iloc[::-1]
    fig_h = max(4.2, 0.38 * len(plot_df) + 1.2)
    fig, ax = plt.subplots(figsize=(10.5, fig_h))
    values = plot_df[metric_col].astype(float).to_numpy() if not plot_df.empty else []
    vmin, vmax = (float(min(values)), float(max(values))) if len(values) else (0.0, 1.0)
    if vmax <= vmin:
        vmax = vmin + 1e-9
    norm = colors.Normalize(vmin=vmin, vmax=vmax)
    cmap = cm.get_cmap("viridis")
    bar_colors = [cmap(norm(v)) for v in values]
    bars = ax.barh(plot_df["node"], plot_df[metric_col], color=bar_colors, edgecolor="#1f2937", linewidth=0.3)
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.set_xlabel(metric_col)
    ax.set_ylabel("Domain")
    ax.grid(axis="x", linestyle="--", alpha=0.25)
    max_val = float(plot_df[metric_col].max()) if not plot_df.empty else 0
    xpad = max_val * 0.015 if max_val else 0.01
    for bar in bars:
        width = bar.get_width()
        label = f"{width:.4f}" if abs(width) < 1 else f"{width:,.2f}"
        ax.text(width + xpad, bar.get_y() + bar.get_height() / 2, label, va="center", fontsize=8)
    sm = cm.ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, fraction=0.035, pad=0.02)
    cbar.set_label("Low → High score", rotation=90)
    ax.set_xlim(0, max_val * 1.12 if max_val else 1)
    fig.tight_layout()
    buff = io.BytesIO()
    fig.savefig(buff, format="svg", bbox_inches="tight")
    plt.close(fig)
    return buff.getvalue()


def show_metric_bar(df: pd.DataFrame, metric_col: str, title: str, top_n: int = 15):
    svg = metric_bar_svg(df, metric_col, title, top_n)
    svg_text = svg.decode("utf-8")
    components.html(f"<div style='width:100%; overflow-x:auto; background:white; padding:8px; border-radius:10px;'>{svg_text}</div>", height=520, scrolling=True)
    st.download_button(f"⬇️ Download SVG: {title}", data=svg_text.encode("utf-8"), file_name=f"{metric_col}_top{top_n}.svg", mime="image/svg+xml")


def color_for_value(value: float, min_val: float, max_val: float) -> str:
    if max_val <= min_val:
        t = 0.5
    else:
        t = (value - min_val) / (max_val - min_val)
    start = (42, 157, 244)
    end = (215, 38, 61)
    rgb = tuple(int(start[i] + (end[i] - start[i]) * t) for i in range(3))
    return "#%02x%02x%02x" % rgb


def make_memetracker_network_html(edges_df: pd.DataFrame, values_df: pd.DataFrame, metric_col: str, max_edges: int = 800) -> str:
    edges_df = edges_df.sort_values("weight", ascending=False).head(max_edges).copy()
    values_df = values_df.drop_duplicates("node").copy()
    value_map = values_df.set_index("node")[metric_col].to_dict() if metric_col in values_df.columns and not values_df.empty else {}
    community_map = values_df.set_index("node")["community"].to_dict() if "community" in values_df.columns and not values_df.empty else {}
    vals = [float(v) for v in value_map.values() if pd.notna(v)]
    min_val, max_val = (min(vals), max(vals)) if vals else (0, 1)
    net = Network(height="760px", width="100%", bgcolor="#0b1020", font_color="#f7f7f7", directed=True)
    net.barnes_hut(gravity=-15000, central_gravity=0.2, spring_length=150, spring_strength=0.02)
    nodes = set(edges_df["source"]).union(set(edges_df["target"]))
    for node in nodes:
        val = float(value_map.get(node, 0) or 0)
        comm = community_map.get(node, "-")
        color = color_for_value(val, min_val, max_val)
        size = 10 + 35 * ((val - min_val) / (max_val - min_val) if max_val > min_val else 0.4)
        net.add_node(node, label=node[:28], title=f"Domain: {html.escape(node)}<br>{metric_col}: {val:.6f}<br>Community: {comm}", color=color, size=size)
    max_w = float(edges_df["weight"].max()) if not edges_df.empty else 1
    for _, row in edges_df.iterrows():
        width = 1 + 7 * (float(row["weight"]) / max_w if max_w else 0)
        net.add_edge(row["source"], row["target"], value=float(row["weight"]), width=width, title=f"{row['source']} → {row['target']}<br>weight: {row['weight']}")
    net.set_options(
        """
        const options = {
          "nodes": {"borderWidth": 1, "font": {"size": 14, "face": "Tahoma"}},
          "edges": {"smooth": {"type": "continuous"}, "arrows": {"to": {"enabled": true, "scaleFactor": 0.4}}, "color": {"color": "#9aa4b2"}},
          "interaction": {"hover": true, "navigationButtons": true, "keyboard": true},
          "physics": {"enabled": true, "stabilization": {"iterations": 250}}
        }
        """
    )
    legend = """
    <div style="position:absolute;top:12px;left:12px;z-index:99;background:rgba(11,16,32,.90);color:#fff;padding:12px;border-radius:10px;font-family:Tahoma;font-size:13px;border:1px solid #334155;min-width:235px;">
      <b>Legend</b><br>
      <div style="height:12px;margin:7px 0;border-radius:999px;background:linear-gradient(90deg,#2a9df4,#35b779,#fde725,#d7263d);"></div>
      Node color: low → high selected metric<br>
      Node size: selected metric value<br>
      Edge width: hyperlink frequency<br>
      Arrow: source domain links to target domain
    </div>
    """
    return net.generate_html(notebook=False).replace("<body>", "<body>" + legend)


def metric_result_summary(df: pd.DataFrame, metric_col: str) -> str:
    if df is None or df.empty or metric_col not in df.columns:
        return "ยังไม่มีผลลัพธ์ของ metric นี้ ให้กด Run centrality ก่อน"
    tmp = df[["node", metric_col]].copy()
    tmp[metric_col] = sanitize_numeric(tmp[metric_col])
    tmp = tmp.sort_values(metric_col, ascending=False).reset_index(drop=True)
    top = str(tmp.loc[0, "node"])
    top_score = float(tmp.loc[0, metric_col])
    unique_scores = tmp[metric_col].round(10).nunique()
    if metric_col == "degree":
        return f"Degree ใช้ดู domain ที่มีความสัมพันธ์โดยตรงมากที่สุด ผลลัพธ์สูงสุดคือ `{top}` ({top_score:,.4f}) แปลว่ามี hyperlink connection เด่นใน sample นี้"
    if metric_col == "betweenness":
        return f"Betweenness ใช้ดู domain ที่เป็นสะพานเชื่อมกลุ่มต่าง ๆ ผลลัพธ์สูงสุดคือ `{top}` ({top_score:,.4f})"
    if metric_col == "closeness":
        if unique_scores == 1:
            return "Closeness ออกมาเท่ากันทั้งหมด เพราะ sample/projection อาจมี component เล็กหรือ node ที่แสดงเข้าถึง reachable neighbors ได้ด้วยระยะเฉลี่ย 1 step จึงแยกความสำคัญด้วย metric นี้ได้ไม่ดี ควรอ่านร่วมกับ Degree, Betweenness และ PageRank"
        return f"Closeness วัดว่า domain เข้าถึง domain อื่นได้ใกล้/เร็วแค่ไหน ผลลัพธ์สูงสุดคือ `{top}` ({top_score:,.4f})"
    if metric_col == "eigenvector":
        return f"Eigenvector ให้คะแนนสูงกับ domain ที่เชื่อมกับ domain สำคัญ ผลลัพธ์สูงสุดคือ `{top}` ({top_score:,.4f})"
    if metric_col == "pagerank":
        return f"PageRank เหมาะกับกราฟ directed hyperlink เพราะดูทั้งจำนวนลิงก์เข้าและคุณภาพของ node ที่ลิงก์มา ผลลัพธ์สูงสุดคือ `{top}` ({top_score:,.4f})"
    return f"node สูงสุดคือ `{top}` ({top_score:,.4f})"


def louvain_result_summary(louvain_df: pd.DataFrame, summary_df: pd.DataFrame | None = None) -> str:
    if louvain_df is None or louvain_df.empty:
        return "ยังไม่มีผล Louvain ให้กด Run Louvain ก่อน"
    if summary_df is not None and not summary_df.empty:
        total_comm = int(summary_df["community"].nunique())
        top_row = summary_df.sort_values("node_count", ascending=False).iloc[0]
        top_comm = top_row["community"]
        top_count = int(top_row["node_count"])
        if total_comm == 1:
            return f"ผล Louvain แบ่งได้ community เดียว คือ community {top_comm} จำนวน {top_count:,} nodes อาจเกิดจาก sample เล็กหรือกราฟเชื่อมกันแน่น ถ้าต้องการเห็นหลายกลุ่มให้เพิ่ม Max documents/edges"
        return f"ผล Louvain พบ {total_comm:,} communities โดย community ใหญ่สุดคือ {top_comm} มี {top_count:,} nodes"
    return "ตารางนี้แสดง community ของแต่ละ domain ถ้าเห็นเลขซ้ำหลายแถวอาจเกิดจาก LIMIT/การเรียงผลลัพธ์ ไม่ได้แปลว่าทั้งกราฟมี community เดียวเสมอไป"


CYPHER_CREATE_CONSTRAINTS = """
CREATE CONSTRAINT domain_name IF NOT EXISTS
FOR (d:Domain) REQUIRE d.name IS UNIQUE;
"""
CYPHER_CLEAR_GRAPH = """MATCH (n:Domain) DETACH DELETE n;"""
CYPHER_IMPORT_EDGES = """
UNWIND $rows AS row
MERGE (s:Domain {name: row.source})
MERGE (t:Domain {name: row.target})
MERGE (s)-[r:LINKS_TO]->(t)
SET r.weight = coalesce(r.weight, 0) + toFloat(row.weight);
"""
CYPHER_GRAPH_DROP = """CALL gds.graph.drop($graph_name, false) YIELD graphName RETURN graphName;"""
CYPHER_PROJECT_DIRECTED = """
CALL gds.graph.project(
  $graph_name,
  'Domain',
  {LINKS_TO: {orientation: 'NATURAL', properties: 'weight'}}
)
YIELD graphName, nodeCount, relationshipCount
RETURN graphName, nodeCount, relationshipCount;
"""
CYPHER_PROJECT_UNDIRECTED = """
CALL gds.graph.project(
  $graph_name,
  'Domain',
  {LINKS_TO: {orientation: 'UNDIRECTED', properties: 'weight'}}
)
YIELD graphName, nodeCount, relationshipCount
RETURN graphName, nodeCount, relationshipCount;
"""
CYPHER_DEGREE = """
CALL gds.degree.stream($graph_name, {relationshipWeightProperty: 'weight'})
YIELD nodeId, score
RETURN gds.util.asNode(nodeId).name AS node, score AS degree
ORDER BY degree DESC
LIMIT $limit;
"""
CYPHER_BETWEENNESS = """
CALL gds.betweenness.stream($graph_name)
YIELD nodeId, score
RETURN gds.util.asNode(nodeId).name AS node, score AS betweenness
ORDER BY betweenness DESC
LIMIT $limit;
"""
CYPHER_CLOSENESS = """
CALL gds.closeness.stream($graph_name)
YIELD nodeId, score
RETURN gds.util.asNode(nodeId).name AS node, score AS closeness
ORDER BY closeness DESC
LIMIT $limit;
"""
CYPHER_EIGENVECTOR = """
CALL gds.eigenvector.stream($graph_name, {maxIterations: 30, tolerance: 0.000001, relationshipWeightProperty: 'weight'})
YIELD nodeId, score
RETURN gds.util.asNode(nodeId).name AS node, score AS eigenvector
ORDER BY eigenvector DESC
LIMIT $limit;
"""
CYPHER_PAGERANK = """
CALL gds.pageRank.stream($graph_name, {maxIterations: 30, dampingFactor: 0.85, relationshipWeightProperty: 'weight'})
YIELD nodeId, score
RETURN gds.util.asNode(nodeId).name AS node, score AS pagerank
ORDER BY pagerank DESC
LIMIT $limit;
"""
CYPHER_BRIDGES = """
CALL gds.bridges.stream($graph_name)
YIELD from, to
RETURN gds.util.asNode(from).name AS source, gds.util.asNode(to).name AS target
LIMIT $limit;
"""
CYPHER_LOUVAIN = """
CALL gds.louvain.stream($graph_name, {relationshipWeightProperty: 'weight'})
YIELD nodeId, communityId
RETURN gds.util.asNode(nodeId).name AS node, communityId AS community
ORDER BY community, node
LIMIT $limit;
"""
CYPHER_LOUVAIN_SUMMARY = """
CALL gds.louvain.stream($graph_name, {relationshipWeightProperty: 'weight'})
YIELD nodeId, communityId
WITH communityId AS community, count(*) AS node_count
RETURN community, node_count
ORDER BY node_count DESC, community;
"""

METRIC_INFO = {
    "degree": {"label": "Degree Centrality", "query": CYPHER_DEGREE, "graph": GRAPH_DIRECTED},
    "betweenness": {"label": "Betweenness Centrality", "query": CYPHER_BETWEENNESS, "graph": GRAPH_UNDIRECTED},
    "closeness": {"label": "Closeness Centrality", "query": CYPHER_CLOSENESS, "graph": GRAPH_UNDIRECTED},
    "eigenvector": {"label": "Eigenvector Centrality", "query": CYPHER_EIGENVECTOR, "graph": GRAPH_UNDIRECTED},
    "pagerank": {"label": "PageRank", "query": CYPHER_PAGERANK, "graph": GRAPH_DIRECTED},
}


def import_edges_to_neo4j(cfg: Neo4jConfig, edges_df: pd.DataFrame, clear_first: bool, batch_size: int = 2000) -> dict:
    with get_driver(cfg) as driver:
        run_cypher(driver, cfg.database, CYPHER_CREATE_CONSTRAINTS)
        if clear_first:
            run_cypher(driver, cfg.database, CYPHER_CLEAR_GRAPH)
        rows = edges_df[["source", "target", "weight"]].to_dict("records")
        for i in range(0, len(rows), batch_size):
            run_cypher(driver, cfg.database, CYPHER_IMPORT_EDGES, rows=rows[i : i + batch_size])
        node_count = run_cypher(driver, cfg.database, "MATCH (d:Domain) RETURN count(d) AS count")[0]["count"]
        edge_count = run_cypher(driver, cfg.database, "MATCH ()-[r:LINKS_TO]->() RETURN count(r) AS count")[0]["count"]
        return {"nodes": node_count, "edges": edge_count}


def project_graphs(cfg: Neo4jConfig) -> tuple[dict, dict]:
    with get_driver(cfg) as driver:
        for graph_name in [GRAPH_DIRECTED, GRAPH_UNDIRECTED]:
            try:
                run_cypher(driver, cfg.database, CYPHER_GRAPH_DROP, graph_name=graph_name)
            except Exception:
                pass
        directed = run_cypher(driver, cfg.database, CYPHER_PROJECT_DIRECTED, graph_name=GRAPH_DIRECTED)[0]
        undirected = run_cypher(driver, cfg.database, CYPHER_PROJECT_UNDIRECTED, graph_name=GRAPH_UNDIRECTED)[0]
        return directed, undirected


@st.cache_data(show_spinner=False)
def cached_metric(uri: str, username: str, password: str, database: str, metric: str, limit: int) -> pd.DataFrame:
    cfg = Neo4jConfig(uri, username, password, database)
    info = METRIC_INFO[metric]
    with get_driver(cfg) as driver:
        rows = run_cypher(driver, cfg.database, info["query"], graph_name=info["graph"], limit=limit)
    return pd.DataFrame(rows)


def get_louvain(uri: str, username: str, password: str, database: str, limit: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    cfg = Neo4jConfig(uri, username, password, database)
    with get_driver(cfg) as driver:
        rows = run_cypher(driver, cfg.database, CYPHER_LOUVAIN, graph_name=GRAPH_UNDIRECTED, limit=limit)
        summary = run_cypher(driver, cfg.database, CYPHER_LOUVAIN_SUMMARY, graph_name=GRAPH_UNDIRECTED)
    return pd.DataFrame(rows), pd.DataFrame(summary)


def get_bridges(uri: str, username: str, password: str, database: str, limit: int) -> pd.DataFrame:
    cfg = Neo4jConfig(uri, username, password, database)
    with get_driver(cfg) as driver:
        rows = run_cypher(driver, cfg.database, CYPHER_BRIDGES, graph_name=GRAPH_UNDIRECTED, limit=limit)
    return pd.DataFrame(rows)



# ============================================================
# UI
# ============================================================

def explain_hw2_error(exc: Exception) -> str:
    text = str(exc)
    if "Graph with name" in text and "does not exist" in text:
        return (
            "ยังไม่มี GDS graph projection ค่ะ ให้กดตามลำดับในแท็บ 1: "
            "A) Parse/import dataset → B) Project graph in Neo4j GDS ก่อน แล้วค่อยรันค่า centrality/bridges/Louvain. "
            "ถ้า restart Neo4j ต้องกด B ใหม่ เพราะ GDS projection อยู่ใน memory"
        )
    if "Couldn't connect" in text or "Connection refused" in text:
        return "ต่อ Neo4j ไม่ได้ค่ะ ให้เปิด Docker/Neo4j ก่อน และเช็กว่า Bolt ใช้ bolt://localhost:7687"
    if "Unauthorized" in text or "authentication" in text.lower():
        return "Username หรือ password ของ Neo4j ไม่ถูกต้องค่ะ"
    return text


st.sidebar.title("📚 Navigation")
page = st.sidebar.radio(
    "เลือกงานที่ต้องการดู",
    ["📈 HW1 SET50", "🧠 HW2 Memetracker"],
    index=0,
)
st.sidebar.caption("เลือก HW จากด้านข้าง แล้วตั้งค่าของงานนั้น ๆ ใน sidebar")

# ------------------------------------------------------------
# HW1 page
# ------------------------------------------------------------
if page == "📈 HW1 SET50":
    st.title("📈 HW1: SET50 Social Network")
    st.caption("Social Network Visualization: บริษัท SET50 กับผู้ถือหุ้นใหญ่ 5 อันดับแรก จากข้อมูล SET")

    st.sidebar.divider()
    st.sidebar.header("⚙️ HW1 settings")

    set50 = load_set50_constituents()
    top_n = st.sidebar.slider("จำนวน stakeholder ต่อบริษัท", 1, 10, 5, key="hw1_topn")
    delay_sec = st.sidebar.slider("หน่วงเวลาระหว่างเรียก SET (วินาที)", 0.05, 1.00, 0.15, 0.05, key="hw1_delay")
    physics = st.sidebar.checkbox("เปิด physics ในกราฟ", value=True, key="hw1_physics")
    use_all_set50 = st.sidebar.checkbox("ใช้ SET50 ครบ 50 บริษัท", value=True, key="hw1_use_all_set50_v3")

    sectors = sorted(set50["sector"].dropna().unique())
    if use_all_set50:
        selected_sectors = sectors
        st.sidebar.multiselect(
            "เลือก Sector",
            sectors,
            default=sectors,
            key="hw1_sector_all_display_v3",
            disabled=True,
            help="โหมดนี้เลือกทุก Sector เพื่อให้ได้ SET50 ครบ 50 บริษัท",
        )
    else:
        selected_sectors = st.sidebar.multiselect(
            "เลือก Sector",
            sectors,
            default=sectors,
            key="hw1_sector_custom_v3",
        )
    sector_filtered = set50[set50["sector"].isin(selected_sectors)]

    if use_all_set50:
        selected_symbols = sector_filtered["symbol"].tolist()
        st.sidebar.multiselect(
            "เลือกหุ้น SET50",
            sector_filtered["symbol"].tolist(),
            default=selected_symbols,
            key="hw1_symbols_all_display_v3",
            disabled=True,
            help="โหมดนี้เลือกหุ้นครบตามไฟล์ SET50",
        )
    else:
        selected_symbols = st.sidebar.multiselect(
            "เลือกหุ้น SET50",
            sector_filtered["symbol"].tolist(),
            default=sector_filtered["symbol"].tolist(),
            key="hw1_symbols_custom_v3",
        )

    fetch_hw1 = st.sidebar.button("🔄 ดึงข้อมูล SET และสร้างกราฟ", type="primary", use_container_width=True, key="hw1_fetch")
    if st.sidebar.button("ล้าง cache HW1", use_container_width=True, key="hw1_clear"):
        fetch_shareholders_for_symbols.clear()
        st.sidebar.success("ล้าง cache แล้ว")

    with st.expander("อ่านก่อนส่งงาน", expanded=True):
        st.markdown(
            f"""
            **การตีความโจทย์ในงานนี้**
            - บริษัท: ใช้รายชื่อ **SET50 / SET50FF ช่วง 1 ม.ค. 2026 - 30 มิ.ย. 2026** จากเอกสาร SET
            - Stakeholders 5 ราย: ใช้ **ผู้ถือหุ้นใหญ่ 5 อันดับแรกของแต่ละบริษัท** จากหน้า Shareholders ของ SET
            - น้ำหนักเส้นในกราฟ: ใช้ **% การถือหุ้น** ซึ่งเป็นค่าจริงจาก SET
            - ค่าเริ่มต้นเลือก **SET50 ครบ 50 บริษัท** ถ้าดึงสำเร็จน้อยกว่า 50 ให้ดู error รายบริษัท เพราะ SET อาจจำกัดการเรียกข้อมูลชั่วคราว
            - แหล่งรายชื่อ SET50: [SET50/SET100 H1 2026 PDF]({SET50_SOURCE_PDF})
            - หน้า SET50 constituents: [ตลาดหลักทรัพย์แห่งประเทศไทย]({SET_CONSTITUENTS_PAGE})
            """
        )

    if fetch_hw1:
        if not selected_symbols:
            st.warning("กรุณาเลือกหุ้นอย่างน้อย 1 ตัว")
        else:
            with st.spinner("กำลังดึงข้อมูลผู้ถือหุ้นจริงจาก SET..."):
                edges_df, errors = fetch_shareholders_for_symbols(tuple(selected_symbols), int(top_n), float(delay_sec))
            if edges_df.empty:
                st.error("ดึงข้อมูลจาก SET ไม่สำเร็จ ลองเลือกหุ้นน้อยลง หรือกดใหม่ภายหลัง")
                if errors:
                    with st.expander("รายละเอียด error"):
                        st.write(errors)
            else:
                edges_df = edges_df.sort_values(["symbol", "stakeholder_rank"], na_position="last").reset_index(drop=True)
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("บริษัทที่ดึงสำเร็จ", f"{edges_df['symbol'].nunique()} บริษัท")
                m2.metric("Stakeholder ไม่ซ้ำ", f"{edges_df['stakeholder_name'].nunique()} ราย")
                m3.metric("ความสัมพันธ์ในกราฟ", f"{len(edges_df)} เส้น")
                m4.metric("ดึงข้อมูลล่าสุด", edges_df["fetched_at"].max())

                if errors:
                    st.warning(f"มีบางบริษัทดึงข้อมูลไม่สำเร็จ {len(errors)} รายการ")
                    with st.expander("รายละเอียดบริษัทที่ดึงข้อมูลไม่สำเร็จ"):
                        for err in errors:
                            st.write("-", err)

                st.subheader("🌐 Network Graph: SET50 ↔ Major Shareholders")
                st.caption("โหนดบริษัทใช้สีตาม sector, โหนดสีเหลืองคือผู้ถือหุ้นใหญ่, ความหนาเส้นสะท้อน % การถือหุ้น")
                components.html(build_set50_network_html(edges_df, physics=physics), height=760, scrolling=False)

                left, right = st.columns(2)
                with left:
                    stakeholder_summary = (
                        edges_df.groupby("stakeholder_name")
                        .agg(connected_companies=("symbol", "nunique"), total_percent_share=("percent_share", "sum"))
                        .sort_values(["connected_companies", "total_percent_share"], ascending=False)
                        .reset_index()
                        .rename(columns={"stakeholder_name": "ชื่อ Stakeholder", "connected_companies": "จำนวนบริษัทที่เกี่ยวข้อง", "total_percent_share": "ผลรวมเปอร์เซ็นต์หุ้นในกราฟ"})
                    )
                    st.markdown("**Stakeholder ที่เชื่อมหลายบริษัทที่สุด**")
                    st.dataframe(stakeholder_summary.head(15), use_container_width=True, hide_index=True)
                with right:
                    sector_summary = (
                        edges_df.groupby("sector")
                        .agg(company_count=("symbol", "nunique"), relationship_count=("stakeholder_name", "count"), unique_stakeholder_count=("stakeholder_name", "nunique"), average_percent_share=("percent_share", "mean"))
                        .sort_values("company_count", ascending=False)
                        .reset_index()
                    )
                    st.markdown("**สรุปตาม Sector**")
                    st.dataframe(sector_summary, use_container_width=True, hide_index=True)

                show_cols = ["symbol", "company_name", "sector", "stakeholder_rank", "stakeholder_name", "shares", "percent_share", "book_close_date", "source_url"]
                st.subheader("🧾 ตารางข้อมูลที่ใช้สร้างกราฟ")
                st.dataframe(edges_df[show_cols], use_container_width=True, hide_index=True)
                st.download_button("⬇️ ดาวน์โหลด HW1 CSV", data=to_csv_bytes(edges_df), file_name="hw1_set50_shareholder_edges.csv", mime="text/csv")
    else:
        st.info("กดปุ่ม ‘ดึงข้อมูล SET และสร้างกราฟ’ ที่ sidebar เพื่อเริ่ม HW1")

# ------------------------------------------------------------
# HW2 page — old layout with sidebar controls + inner tabs
# ------------------------------------------------------------
if page == "🧠 HW2 Memetracker":
    st.sidebar.divider()
    st.sidebar.header("🔌 Neo4j connection")
    uri = st.sidebar.text_input("Neo4j URI", value="bolt://localhost:7687", key="hw2_uri_sidebar")
    username = st.sidebar.text_input("Username", value="neo4j", key="hw2_user_sidebar")
    password = st.sidebar.text_input("Password", value="12345678", type="password", key="hw2_pw_sidebar")
    database = st.sidebar.text_input("Database", value="neo4j", key="hw2_db_sidebar")
    cfg = Neo4jConfig(uri, username, password, database)

    if st.sidebar.button("Test connection", use_container_width=True, key="hw2_test_sidebar"):
        try:
            with get_driver(cfg) as driver:
                ok = run_cypher(driver, cfg.database, "RETURN 1 AS ok")
                gds_version = run_cypher(driver, cfg.database, "RETURN gds.version() AS version")
            st.sidebar.success(f"Connected. GDS {gds_version[0]['version']}")
        except Exception as exc:
            st.sidebar.error(explain_hw2_error(exc))

    st.sidebar.divider()
    st.sidebar.header("📁 Dataset")
    dataset_mode = st.sidebar.radio(
        "เลือกแหล่งข้อมูล",
        ["SNAP dropdown (stream from URL)", "Local file path", "Manual URL"],
        index=0,
        key="hw2_dataset_mode_sidebar",
    )
    if dataset_mode == "SNAP dropdown (stream from URL)":
        selected_month = st.sidebar.selectbox(
            "เลือกไฟล์ย่อยของ Memetracker",
            list(SNAP_FILES.keys()),
            index=list(SNAP_FILES.keys()).index("Apr 2009 (โจทย์อาจารย์)"),
            key="hw2_month_sidebar",
        )
        dataset_path = snap_url(SNAP_FILES[selected_month])
        st.sidebar.caption(f"จะอ่านจาก URL: {SNAP_FILES[selected_month]}")
    elif dataset_mode == "Local file path":
        dataset_path = st.sidebar.text_input("Path to .txt/.txt.gz", value="quotes_2009-04.txt.gz", key="hw2_local_sidebar")
    else:
        dataset_path = st.sidebar.text_input("Dataset URL", value=snap_url("quotes_2009-04.txt.gz"), key="hw2_manual_sidebar")

    st.sidebar.caption("แนะนำเริ่มด้วย 50k–100k documents ก่อน ถ้าคอมไหวค่อยเพิ่ม")
    max_docs = st.sidebar.number_input("Max documents to scan", min_value=1000, max_value=10_000_000, value=100_000, step=10_000, key="hw2_max_docs_sidebar")
    max_edges_kept = st.sidebar.number_input("Max unique edges kept", min_value=1000, max_value=2_000_000, value=50_000, step=5000, key="hw2_max_edges_sidebar")
    clear_before = st.sidebar.checkbox("Clear old Domain graph before import", value=True, key="hw2_clear_sidebar")

    st.sidebar.divider()
    st.sidebar.header("📊 Visualization")
    result_limit = st.sidebar.number_input("Top N rows per metric", min_value=10, max_value=5000, value=100, step=10, key="hw2_result_limit_sidebar")
    chart_top_n = st.sidebar.slider("Top N bars in charts", min_value=5, max_value=50, value=15, key="hw2_chart_topn_sidebar")
    network_edge_limit = st.sidebar.slider("Network edges to visualize", min_value=50, max_value=2000, value=600, step=50, key="hw2_network_edge_limit_sidebar")

    st.title("🧠 HW2 Big Data Network Analysis: Memetracker")
    st.caption("Visualization ค่า Centrality โดยคำนวณผ่าน Neo4j Cypher/GDS เท่านั้น ไม่ใช้ NetworkX หรือ Python คำนวณ Centrality")

    with st.expander("📌 อ่านก่อนทำงาน", expanded=True):
        st.markdown(
            f"""
            **โจทย์:** Visualization of centrality values จาก dataset `quotes_2009-04.txt.gz` ของ SNAP Memetracker  
            **Dataset ใหญ่มาก:** แอปนี้มี 3 ทางเลือก: เลือกไฟล์จาก SNAP dropdown แล้วอ่านแบบ streaming จาก URL, ใส่ path ไฟล์ local, หรือใส่ URL เอง  
            **หลักการจัดการไฟล์ใหญ่:** อ่านทีละบรรทัดและจำกัดจำนวน documents/edges จึงไม่โหลดไฟล์ทั้ง 10GB+ เข้า RAM  
            **Network ที่ใช้ในแอป:** สร้างกราฟระดับ domain จาก hyperlink ใน Memetracker
            - `P` = URL ของเอกสารต้นทาง
            - `L` = hyperlink ที่เอกสารนั้นชี้ไป
            - Node = web domain เช่น `nytimes.com`, `cnn.com`
            - Edge = source domain ลิงก์ไป target domain
            - Weight = จำนวนครั้งที่พบลิงก์นั้นในไฟล์

            **แหล่งข้อมูล:** [SNAP Memetracker dataset]({SNAP_PAGE}) / [ไฟล์ April 2009]({snap_url('quotes_2009-04.txt.gz')})
            """
        )

    tab_import, tab_network, tab_metrics, tab_bridges, tab_louvain, tab_cypher = st.tabs(
        [
            "1) Import + Projection",
            "2) Network graph",
            "3) Centrality values",
            "4) Bridges",
            "5) Louvain community",
            "6) Cypher + Notes",
        ]
    )

    with tab_import:
        st.header("1) Import + GDS graph projection")
        st.markdown(
            """
            ขั้นนี้จะอ่านไฟล์ Memetracker แบบ streaming แล้ว aggregate เป็นกราฟ domain hyperlink จากนั้น import เข้า Neo4j  
            **หมายเหตุ:** ค่ากลางทั้งหมดจะคำนวณใน Neo4j ด้วย Cypher/GDS ไม่ได้คำนวณด้วย Python
            """
        )
        with st.expander("ไฟล์ย่อยใน SNAP Memetracker ที่เลือกได้", expanded=False):
            file_table = pd.DataFrame([{"month": k, "file": v, "url": snap_url(v)} for k, v in SNAP_FILES.items()])
            st.dataframe(file_table, use_container_width=True, hide_index=True)
            st.caption("ไฟล์เหล่านี้เป็นรายเดือนตามหน้า SNAP; เลือกจาก dropdown ใน sidebar ได้")

        st.warning("สำคัญ: ต้องทำ A) import ก่อน แล้วกด B) Project graph ก่อน จึงจะคำนวณ centrality / Louvain / Bridges ได้")

        col_a, col_b = st.columns(2)
        with col_a:
            run_import = st.button("A) Parse file/URL and import to Neo4j", type="primary", use_container_width=True, key="hw2_tab_import_btn")
        with col_b:
            run_project = st.button("B) Project graph in Neo4j GDS", use_container_width=True, key="hw2_tab_project_btn")

        if run_import:
            if (not is_url(dataset_path)) and (not Path(str(dataset_path)).exists()):
                st.error(f"ไม่พบไฟล์ local: {dataset_path}")
                st.info("ถ้าไม่อยากโหลดไฟล์ใหญ่ ให้เลือกโหมด SNAP dropdown เพื่ออ่านจาก URL แบบ streaming")
            else:
                progress_placeholder = st.empty()

                def cb(docs, edges, links):
                    progress_placeholder.info(f"อ่านแล้ว {docs:,} documents | unique edges {edges:,} | links used {links:,}")

                try:
                    with st.spinner("กำลัง parse dataset แบบ streaming..."):
                        edges_df, stats = parse_memetracker_domain_edges(
                            str(dataset_path),
                            max_documents=int(max_docs),
                            max_edges_kept=int(max_edges_kept),
                            progress_callback=cb,
                        )
                    progress_placeholder.empty()
                    st.session_state["hw2_edges_df"] = edges_df
                    st.session_state["hw2_stats"] = stats
                    st.success("Parse เสร็จ")
                    st.json(stats)
                    st.dataframe(edges_df.head(50), use_container_width=True, hide_index=True)
                    st.download_button("Download parsed edge list CSV", data=to_csv_bytes(edges_df), file_name="memetracker_domain_edges_sample.csv", mime="text/csv")

                    if edges_df.empty:
                        st.warning("ไม่มี edge ที่ parse ได้")
                    else:
                        with st.spinner("กำลัง import edge list เข้า Neo4j..."):
                            counts = import_edges_to_neo4j(cfg, edges_df, clear_first=bool(clear_before))
                        st.session_state["hw2_counts"] = counts
                        st.success("Import เข้า Neo4j สำเร็จ")
                        st.json(counts)
                        cached_metric.clear()
                except Exception as exc:
                    progress_placeholder.empty()
                    st.error("Parse/import ไม่สำเร็จ")
                    st.code(explain_hw2_error(exc), language="text")

        if run_project:
            try:
                with st.spinner("Creating directed and undirected GDS projections..."):
                    directed, undirected = project_graphs(cfg)
                st.session_state["hw2_projection"] = {"directed": directed, "undirected": undirected}
                st.success("สร้าง GDS graph projection สำเร็จ")
                c1, c2 = st.columns(2)
                c1.subheader("Directed graph")
                c1.json(directed)
                c2.subheader("Undirected graph")
                c2.json(undirected)
                cached_metric.clear()
            except Exception as exc:
                st.error("สร้าง projection ไม่สำเร็จ")
                st.code(explain_hw2_error(exc), language="text")

        with st.expander("ใช้ dataset ตัวอย่างเล็ก ๆ เพื่อทดสอบแอป"):
            sample = pd.DataFrame(
                [
                    {"source": "nytimes.com", "target": "cnn.com", "weight": 12},
                    {"source": "nytimes.com", "target": "washingtonpost.com", "weight": 8},
                    {"source": "cnn.com", "target": "reuters.com", "weight": 10},
                    {"source": "abcnews.go.com", "target": "nytimes.com", "weight": 5},
                    {"source": "politico.com", "target": "washingtonpost.com", "weight": 7},
                    {"source": "huffpost.com", "target": "cnn.com", "weight": 6},
                    {"source": "reuters.com", "target": "bbc.co.uk", "weight": 11},
                    {"source": "bbc.co.uk", "target": "reuters.com", "weight": 4},
                    {"source": "dailykos.com", "target": "huffpost.com", "weight": 9},
                    {"source": "blogspot.com", "target": "dailykos.com", "weight": 6},
                ]
            )
            st.dataframe(sample, use_container_width=True, hide_index=True)
            if st.button("Import sample + Project", use_container_width=True, key="hw2_sample_btn"):
                try:
                    counts = import_edges_to_neo4j(cfg, sample, clear_first=True)
                    directed, undirected = project_graphs(cfg)
                    st.session_state["hw2_edges_df"] = sample
                    st.session_state["hw2_counts"] = counts
                    st.session_state["hw2_projection"] = {"directed": directed, "undirected": undirected}
                    st.success("นำเข้าข้อมูลตัวอย่างและสร้าง projection แล้ว")
                    st.json({"counts": counts, "directed": directed, "undirected": undirected})
                except Exception as exc:
                    st.error("นำเข้าข้อมูลตัวอย่างไม่สำเร็จ")
                    st.code(explain_hw2_error(exc), language="text")

    with tab_network:
        st.header("2) Network graph visualization")
        st.markdown("กราฟนี้ใช้ edge ที่ parse/import แล้ว โดย node คือ domain และ edge คือ hyperlink ระหว่าง domain")
        if "hw2_edges_df" not in st.session_state:
            st.info("กด A) Parse/import dataset ก่อน จึงจะมี edge list สำหรับวาด graph")
        else:
            selected_metric_net = st.selectbox("เลือก metric สำหรับสี/ขนาด node", list(METRIC_INFO.keys()), format_func=lambda m: METRIC_INFO[m]["label"], key="hw2_network_metric")
            if st.button("Load network graph", use_container_width=True, key="hw2_load_network"):
                try:
                    metric_df = cached_metric(uri, username, password, database, selected_metric_net, int(result_limit))
                    louvain_df, _ = get_louvain(uri, username, password, database, int(result_limit))
                    values = metric_df.merge(louvain_df.drop_duplicates("node"), on="node", how="left") if not metric_df.empty else pd.DataFrame()
                    graph_html = make_memetracker_network_html(st.session_state["hw2_edges_df"], values, selected_metric_net, max_edges=int(network_edge_limit))
                    st.caption("สีและขนาด node สะท้อน metric ที่เลือก ส่วนความหนาของเส้นสะท้อนจำนวน hyperlink")
                    components.html(graph_html, height=780, scrolling=True)
                except Exception as exc:
                    st.error("ยังโหลดกราฟไม่ได้")
                    st.code(explain_hw2_error(exc), language="text")

    with tab_metrics:
        st.header("3) Visualization of centrality values")
        st.markdown("คำนวณด้วย Cypher/GDS จาก Neo4j เท่านั้น แล้ว Streamlit ทำหน้าที่แสดงผล")
        selected_metric = st.selectbox("Metric", list(METRIC_INFO.keys()), format_func=lambda m: METRIC_INFO[m]["label"], key="hw2_metric_tabs")
        if st.button("Run selected centrality Cypher", type="primary", use_container_width=True, key="hw2_run_selected_metric"):
            try:
                df = cached_metric(uri, username, password, database, selected_metric, int(result_limit))
                st.session_state[f"hw2_{selected_metric}"] = df
            except Exception as exc:
                st.error("ยังคำนวณไม่ได้")
                st.code(explain_hw2_error(exc), language="text")
        df_metric = st.session_state.get(f"hw2_{selected_metric}")
        if isinstance(df_metric, pd.DataFrame) and not df_metric.empty:
            st.info(metric_result_summary(df_metric, selected_metric))
            st.dataframe(df_metric, use_container_width=True, hide_index=True)
            show_metric_bar(df_metric, selected_metric, f"Top {int(chart_top_n)} {METRIC_INFO[selected_metric]['label']}", int(chart_top_n))
        else:
            st.info("เลือก metric แล้วกด Run selected centrality Cypher")

    with tab_bridges:
        st.header("4) Bridges")
        st.markdown("Bridge คือเส้นที่ถ้าตัดออกแล้วอาจทำให้เครือข่ายแยกเป็น component เพิ่ม ใช้ดูความเปราะบางของกราฟ")
        if st.button("Run Bridges Cypher", use_container_width=True, key="hw2_run_bridges"):
            try:
                bridges_df = get_bridges(uri, username, password, database, int(result_limit))
                st.session_state["hw2_bridges"] = bridges_df
            except Exception as exc:
                st.error("Bridges ยังรันไม่ได้")
                st.code(explain_hw2_error(exc), language="text")
        bridges_df = st.session_state.get("hw2_bridges")
        if isinstance(bridges_df, pd.DataFrame):
            if bridges_df.empty:
                st.info("ไม่พบ bridge edge ใน sample นี้ แปลว่าการตัดเส้นเดียวไม่ทำให้ component แตกเพิ่ม หรือ sample ยังเชื่อมกันแน่น")
            else:
                st.dataframe(bridges_df, use_container_width=True, hide_index=True)
                st.download_button("⬇️ Download Bridges CSV", data=to_csv_bytes(bridges_df), file_name="bridges.csv", mime="text/csv")

    with tab_louvain:
        st.header("5) Louvain community detection")
        st.markdown("Louvain ใช้จัดกลุ่ม domain ที่เชื่อมโยงกันหนาแน่นกว่ากลุ่มอื่น ๆ")
        if st.button("Run Louvain Cypher", use_container_width=True, key="hw2_run_louvain"):
            try:
                louvain_df, louvain_summary = get_louvain(uri, username, password, database, int(result_limit))
                st.session_state["hw2_louvain"] = louvain_df
                st.session_state["hw2_louvain_summary"] = louvain_summary
            except Exception as exc:
                st.error("Louvain ยังรันไม่ได้")
                st.code(explain_hw2_error(exc), language="text")
        louvain_df = st.session_state.get("hw2_louvain")
        summary_df = st.session_state.get("hw2_louvain_summary")
        if isinstance(louvain_df, pd.DataFrame):
            st.info(louvain_result_summary(louvain_df, summary_df))
            st.dataframe(louvain_df, use_container_width=True, hide_index=True)
            if isinstance(summary_df, pd.DataFrame) and not summary_df.empty:
                st.markdown("**Community size**")
                st.dataframe(summary_df, use_container_width=True, hide_index=True)
                chart_df = summary_df.rename(columns={"community": "node", "node_count": "community_size"}).copy()
                chart_df["node"] = chart_df["node"].astype(str)
                show_metric_bar(chart_df, "community_size", "Louvain community size", min(30, len(chart_df)))

    with tab_cypher:
        st.header("6) Cypher + Notes")
        st.markdown("รวม Cypher หลักที่ใช้ในงาน เพื่อใช้ประกอบรายงานหรือ screenshot ส่งอาจารย์")
        with st.expander("Create constraint", expanded=True):
            st.markdown("**Note:** ทำให้ Domain ไม่ซ้ำ และช่วยให้ MERGE เร็วขึ้น")
            st.code(CYPHER_CREATE_CONSTRAINTS, language="cypher")
        with st.expander("Project directed / undirected graph", expanded=False):
            st.markdown("**Note:** Directed ใช้กับ Degree/PageRank/Eigenvector ส่วน Undirected ใช้กับ Betweenness/Closeness/Bridges/Louvain")
            st.code(CYPHER_PROJECT_DIRECTED, language="cypher")
            st.code(CYPHER_PROJECT_UNDIRECTED, language="cypher")
        with st.expander("Centrality queries", expanded=False):
            st.code(CYPHER_DEGREE, language="cypher")
            st.code(CYPHER_BETWEENNESS, language="cypher")
            st.code(CYPHER_CLOSENESS, language="cypher")
            st.code(CYPHER_EIGENVECTOR, language="cypher")
            st.code(CYPHER_PAGERANK, language="cypher")
        with st.expander("Bridges + Louvain", expanded=False):
            st.code(CYPHER_BRIDGES, language="cypher")
            st.code(CYPHER_LOUVAIN, language="cypher")
        st.markdown(
            """
            **สรุปสำหรับเขียนรายงาน:**  
            หลังจาก import ข้อมูลเข้า Neo4j แล้ว ค่าความเป็นศูนย์กลางทั้งหมดถูกคำนวณด้วย Cypher ผ่าน Neo4j Graph Data Science ได้แก่ Degree, Betweenness, Closeness, Eigenvector, PageRank, Bridges และ Louvain Community Detection. การใช้ Cypher/GDS ช่วยให้ประมวลผลบน graph database ได้โดยตรงและเหมาะกับข้อมูลขนาดใหญ่กว่าการโหลดกราฟทั้งหมดมาไว้ใน Python.
            """
        )
