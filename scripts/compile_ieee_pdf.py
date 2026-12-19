"""Compile NEURALIS_IEEE_Paper.tex and references.bib into a clean IEEE two-column PDF using headless Edge Chromium."""

from __future__ import annotations

import html
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAPER_DIR = ROOT / "docs" / "conference_paper"
TEX_PATH = PAPER_DIR / "NEURALIS_IEEE_Paper.tex"
BIB_PATH = PAPER_DIR / "references.bib"
HTML_PATH = PAPER_DIR / "_ieee_render.html"
PDF_PATH = PAPER_DIR / "NEURALIS_IEEE_Paper.pdf"

EDGE_CANDIDATES = [
    Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
    Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
    Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
]


def decode_tex_accents(s: str) -> str:
    """Convert BibTeX/LaTeX diacritics into Unicode before HTML output."""
    repls = {
        r'\"u': "ü",
        r'\"a': "ä",
        r'\"o': "ö",
        r"\u{g}": "ğ",
        r"\c{s}": "ş",
        r"\v{z}": "ž",
        r"\.I": "İ",
        r"\o": "ø",
        r"\'\i": "í",
        r"\'i": "í",
        r"\i": "ı",
        r"\&": "&",
        r"\%": "%",
        r"\_": "_",
        r"---": "—",
        r"--": "–",
    }
    for k, v in repls.items():
        s = s.replace(k, v)
    return s


def parse_bib(bib_text: str) -> dict[str, dict[str, str]]:
    entries: dict[str, dict[str, str]] = {}
    blocks = re.split(r"@\w+\s*\{", bib_text)[1:]
    for blk in blocks:
        key_match = re.match(r"\s*([^,\s]+)\s*,", blk)
        if not key_match:
            continue
        key = key_match.group(1)
        fields: dict[str, str] = {}
        for fm in re.finditer(r"(\w+)\s*=\s*\{((?:[^{}]|\{[^{}]*\})*)\}", blk, flags=re.S):
            k = fm.group(1).lower()
            v = re.sub(r"\s+", " ", fm.group(2)).strip()
            v = decode_tex_accents(v).replace("{", "").replace("}", "")
            fields[k] = v
        entries[key] = fields
    return entries


def format_bib_item(idx: int, fields: dict[str, str]) -> str:
    author = html.escape(fields.get("author", ""))
    title = html.escape(fields.get("title", ""))
    venue = html.escape(fields.get("journal") or fields.get("booktitle") or "")
    year = html.escape(fields.get("year", ""))
    vol = html.escape(fields.get("volume", ""))
    num = html.escape(fields.get("number", ""))
    pages = html.escape(fields.get("pages", ""))
    doi = html.escape(fields.get("doi", ""))
    parts = [f"[{idx}] {author}, &ldquo;{title},&rdquo; <i>{venue}</i>"]
    if vol:
        parts.append(f", vol. {vol}")
    if num:
        parts.append(f", no. {num}")
    if pages:
        parts.append(f", pp. {pages}")
    if year:
        parts.append(f", {year}")
    if doi:
        parts.append(f", doi: {doi}")
    parts.append(".")
    return "".join(parts)


def find_brace_arg(text: str, start_brace: int) -> tuple[str, int]:
    """Return content inside {...} starting at start_brace and index after matching '}'."""
    depth = 0
    i = start_brace
    while i < len(text):
        ch = text[i]
        if ch == "{" and (i == 0 or text[i - 1] != "\\"):
            depth += 1
        elif ch == "}" and (i == 0 or text[i - 1] != "\\"):
            depth -= 1
            if depth == 0:
                return text[start_brace + 1 : i], i + 1
        i += 1
    return text[start_brace + 1 :], len(text)


def render_math(expr: str) -> str:
    """Convert LaTeX math expressions to clean inline/display HTML without leftover backslashes."""
    s = expr.strip()
    # Replace \frac{A}{B} safely (bounded iterations)
    for _ in range(20):
        if r"\frac{" not in s:
            break
        pos = s.find(r"\frac{")
        num, after_num = find_brace_arg(s, pos + 5)
        if after_num < len(s) and s[after_num] == "{":
            den, after_den = find_brace_arg(s, after_num)
            rep = f'<span class="frac"><span class="num">{render_math(num)}</span><span class="den">{render_math(den)}</span></span>'
            s = s[:pos] + rep + s[after_den:]
        else:
            break

    for cmd in (r"\text", r"\mathrm", r"\textbf"):
        for _ in range(20):
            needle = f"{cmd}{{"
            if needle not in s:
                break
            pos = s.find(needle)
            brace_pos = s.find("{", pos)
            arg, after = find_brace_arg(s, brace_pos)
            if cmd == r"\textbf":
                s = s[:pos] + f"<b>{render_math(arg)}</b>" + s[after:]
            else:
                s = s[:pos] + f'<span class="rm">{render_math(arg)}</span>' + s[after:]

    for accent_cmd, suffix in ((r"\tilde{", "&#771;"), (r"\bar{", "&#772;"), (r"\hat{", "&#770;")):
        for _ in range(20):
            if accent_cmd not in s:
                break
            pos = s.find(accent_cmd)
            brace_pos = s.find("{", pos)
            arg, after = find_brace_arg(s, brace_pos)
            s = s[:pos] + f"{render_math(arg)}{suffix}" + s[after:]

    for _ in range(10):
        if r"\sqrt{" not in s:
            break
        pos = s.find(r"\sqrt{")
        arg, after = find_brace_arg(s, pos + 5)
        s = s[:pos] + f"&radic;{render_math(arg)}" + s[after:]

    s = s.replace(r"\arg\max_", '<span class="rm">argmax</span>_')

    tokens = {
        r"\log": '<span class="rm">log</span>',
        r"\sim": "&sim;",
        r"\mathbb{R}": "ℝ",
        r"\mathcal{U}": "U",
        r"\left(": "(",
        r"\right)": ")",
        r"\left[": "[",
        r"\right]": "]",
        r"\big(": "(",
        r"\big)": ")",
        r"\bigl(": "(",
        r"\bigr)": ")",
        r"\quad": "&emsp;",
        r"\qquad": "&emsp;&emsp;",
        r"\sum": "&Sigma;",
        r"\in": "&isin;",
        r"\top": "ᵀ",
        r"\odot": "&odot;",
        r"\times": "&times;",
        r"\cdot": "&middot;",
        r"\rightarrow": "&rarr;",
        r"\bmod": " mod ",
        r"\pm": "&plusmn;",
        r"\le": "&le;",
        r"\ge": "&ge;",
        r"\dots": "&hellip;",
        r"\kappa": "&kappa;",
        r"\mu": "&mu;",
        r"\nu": "&nu;",
        r"\beta": "&beta;",
        r"\lambda": "&lambda;",
        r"\Lambda": "&Lambda;",
        r"\sigma": "&sigma;",
        r"\epsilon": "&epsilon;",
        r"\Delta": "&Delta;",
        r"\eta": "&eta;",
        r"\min": "min",
        r"\|": "&parallel;",
        r"\{": "{",
        r"\}": "}",
        r"\,": " ",
        r"\!": "",
        r"\ ": " ",
    }
    for k, v in tokens.items():
        s = s.replace(k, v)

    # Subscripts and superscripts (bounded passes)
    for _ in range(5):
        s_new = re.sub(r"\^\{([^{}]+)\}", r"<sup>\1</sup>", s)
        s_new = re.sub(r"_\{([^{}]+)\}", r"<sub>\1</sub>", s_new)
        if s_new == s:
            break
        s = s_new
    s = re.sub(r"\^([A-Za-z0-9'ᵀ])", r"<sup>\1</sup>", s)
    s = re.sub(r"_([A-Za-z0-9,:])", r"<sub>\1</sub>", s)
    s = s.replace("{", "").replace("}", "")
    return s


def expand_macro_braces(text: str, macro: str, open_tag: str, close_tag: str) -> str:
    """Safely expand \\textbf{...}, \\textit{...}, \\texttt{...} including nested markup."""
    needle = f"\\{macro}{{"
    for _ in range(100):
        if needle not in text:
            break
        pos = text.find(needle)
        brace_pos = text.find("{", pos)
        inner, end_pos = find_brace_arg(text, brace_pos)
        text = text[:pos] + open_tag + tex_inline_to_html(inner) + close_tag + text[end_pos:]
    return text


def tex_inline_to_html(s: str) -> str:
    # Protect literal $...$ blocks first so inner braces remain intact
    math_blocks: list[str] = []

    def _stash_math(m: re.Match[str]) -> str:
        idx = len(math_blocks)
        math_blocks.append(f'<span class="math">{render_math(m.group(1))}</span>')
        return f"@@MATH{idx}@@"

    s = re.sub(r"\$([^$]+)\$", _stash_math, s)

    # Expand nested \textbf, \textit, \texttt cleanly
    s = expand_macro_braces(s, "textbf", "<b>", "</b>")
    s = expand_macro_braces(s, "textit", "<i>", "</i>")
    s = expand_macro_braces(s, "texttt", "<code>", "</code>")

    repls = {
        r"\&": "&amp;",
        r"\%": "%",
        r"\_": "_",
        r"\{": "{",
        r"\}": "}",
        r".\ ": ". ",
        r"vs.\ ": "vs. ",
        r"\ ": " ",
        "---": "&mdash;",
        "--": "&ndash;",
        "~": "&nbsp;",
        "``": "&ldquo;",
        "''": "&rdquo;",
    }
    for k, v in repls.items():
        s = s.replace(k, v)
    s = s.replace("\\", "")

    for idx, mb in enumerate(math_blocks):
        s = s.replace(f"@@MATH{idx}@@", mb)
    return s


def md_table_to_html(md_path: Path, caption: str, wide: bool = False) -> str:
    lines = [ln.strip() for ln in md_path.read_text(encoding="utf-8").splitlines() if ln.strip().startswith("|")]
    if len(lines) < 3:
        return ""
    headers = [c.strip() for c in lines[0].strip("|").split("|")]
    rows = [[c.strip() for c in ln.strip("|").split("|")] for ln in lines[2:]]
    cls = "table-block wide" if wide else "table-block"
    out = [f'<div class="{cls}">', f'<div class="table-cap">{caption}</div>', "<table><thead><tr>"]
    for h in headers:
        h_html = re.sub(r"`([^`]+)`", r"<code>\1</code>", h)
        out.append(f"<th>{tex_inline_to_html(h_html)}</th>")
    out.append("</tr></thead><tbody>")
    for row in rows:
        out.append("<tr>")
        for cell in row:
            cell_html = re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", cell)
            cell_html = re.sub(r"`([^`]+)`", r"<code>\1</code>", cell_html)
            cell_html = tex_inline_to_html(cell_html)
            out.append(f"<td>{cell_html}</td>")
        out.append("</tr>")
    out.append("</tbody></table></div>")
    return "\n".join(out)


def convert_tex_to_html() -> None:
    tex = TEX_PATH.read_text(encoding="utf-8")
    bib = parse_bib(BIB_PATH.read_text(encoding="utf-8"))

    cite_map: dict[str, int] = {}

    def _replace_cite(m: re.Match[str]) -> str:
        keys = [k.strip() for k in m.group(1).split(",")]
        nums = []
        for k in keys:
            if k not in cite_map:
                cite_map[k] = len(cite_map) + 1
            nums.append(str(cite_map[k]))
        return "[" + ", ".join(nums) + "]"

    abs_m = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", tex, flags=re.S)
    kw_m = re.search(r"\\begin\{IEEEkeywords\}(.*?)\\end\{IEEEkeywords\}", tex, flags=re.S)
    abstract_html = tex_inline_to_html(re.sub(r"\\cite\{([^}]+)\}", _replace_cite, abs_m.group(1).strip())) if abs_m else ""
    keywords_html = tex_inline_to_html(kw_m.group(1).strip()) if kw_m else ""

    body_m = re.search(r"\\end\{IEEEkeywords\}(.*?)\\bibliographystyle", tex, flags=re.S)
    body_raw = body_m.group(1) if body_m else ""
    body_raw = "\n".join(ln for ln in body_raw.splitlines() if not ln.lstrip().startswith("%"))
    body_raw = re.sub(r"\\cite\{([^}]+)\}", _replace_cite, body_raw)

    # First assign exact figure numbers in actual document appearance order
    fig_counter = 0
    fig_label_map: dict[str, str] = {}

    def _pre_label_fig(m: re.Match[str]) -> str:
        nonlocal fig_counter
        fig_counter += 1
        lbl = re.search(r"\\label\{([^}]+)\}", m.group(2))
        if lbl:
            fig_label_map[lbl.group(1)] = str(fig_counter)
        return m.group(0)

    re.sub(r"\\begin\{(figure\*?)\}(.*?)\\end\{\1\}", _pre_label_fig, body_raw, flags=re.S)

    tab_refs = {
        "tab:datasets": "I",
        "tab:hyperparams": "II",
        "tab:ablation_pn": "III",
        "tab:ablation_bci_loso": "IV",
        "tab:bci_ws": "V",
        "tab:per_subject": "VI",
        "tab:complexity": "VII",
        "tab:literature": "VIII",
    }
    for k, v in {**fig_label_map, **tab_refs}.items():
        body_raw = body_raw.replace(f"\\ref{{{k}}}", v)

    fig_idx = 0

    def _replace_fig(m: re.Match[str]) -> str:
        nonlocal fig_idx
        fig_idx += 1
        wide = "*" in m.group(1)
        blk = m.group(2)
        img_m = re.search(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", blk)
        cap_m = re.search(r"\\caption\{(.*)\}", blk)
        img_rel = img_m.group(1) if img_m else ""
        cap_txt = tex_inline_to_html(cap_m.group(1)) if cap_m else ""
        cls = "fig-block wide" if wide else "fig-block"
        return f'\n\n<div class="{cls}"><img src="{img_rel}" alt="Fig {fig_idx}"><div class="fig-cap"><b>Fig. {fig_idx}.</b> {cap_txt}</div></div>\n\n'

    body_raw = re.sub(r"\\begin\{(figure\*?)\}(.*?)\\end\{\1\}", _replace_fig, body_raw, flags=re.S)

    table_specs = {
        "tables/table1_datasets": ("TABLE I. DATASET CHARACTERISTICS AND LEAKAGE AUDIT SUMMARY", False),
        "tables/table2_hyperparameters": ("TABLE II. ARCHITECTURE AND TRAINING CONFIGURATION SUMMARY", False),
        "tables/table3_ablation_physionet": ("TABLE III. CONTROLLED ABLATION ON DEDUPLICATED PHYSIONET EEGMMIDB (3 SPLITS)", True),
        "tables/table4_ablation_bci_loso": ("TABLE IV. CONTROLLED 9-FOLD LOSO ABLATION ON BCI COMPETITION IV DATASET 2A", True),
        "tables/table5_bci_within_subject": ("TABLE V. BCI IV 2A CHRONOLOGICAL WITHIN-SUBJECT RUN-6 HOLD-OUT PROGRESSION", False),
        "tables/table6_bci_loso_per_subject": ("TABLE VI. SUBJECT-WISE TEST ACCURACY (%) ON BCI COMPETITION IV 2A (A01–A09)", True),
        "tables/table7_single_vs_ensemble_complexity": ("TABLE VII. SINGLE-MODEL VS. ENSEMBLE TRADE-OFFS AND CPU INFERENCE COMPLEXITY", True),
        "tables/table8_literature_context": ("TABLE VIII. PROTOCOL-EXPLICIT POSITIONING AGAINST LITERATURE AND AUDIT BASELINES", True),
        "tables/table_p3_bci_bands": ("TABLE IX. PHASE 3 BCI IV 2A FREQUENCY-BAND ABLATION (SESSION T -> E, FOLD 0)", True),
        "tables/table_p3_bci_ablations": ("TABLE X. PHASE 3 BCI IV 2A CONTROLLED COMPONENT AND ALIGNMENT ABLATIONS", True),
        "tables/table_p3_bci_baselines": ("TABLE XI. MATCHED BCI IV 2A SESSION T -> E LITERATURE BASELINE COMPARISON", True),
        "tables/table_p3_bci_per_subject": ("TABLE XII. SUBJECT-WISE BCI IV 2A SESSION E TEST ACCURACY (%) (A01-A09)", True),
        "tables/table_p3_physionet_109": ("TABLE XIII. FULL 109-SUBJECT PHYSIONET 5-CLASS BENCHMARK (ZERO POST-SPLIT LEAKAGE)", True),
        "tables/table_p3_recent_2024_2026": ("TABLE XIV. RECENT 2024-2026 MOTOR IMAGERY LITERATURE AND PROTOCOL POSITIONING", True),
    }

    def _replace_table(m: re.Match[str]) -> str:
        t_rel = m.group(1)
        cap, wide = table_specs.get(t_rel, (t_rel, False))
        md_p = ROOT / "reports" / "tables" / f"{Path(t_rel).name}.md"
        if not md_p.exists():
            md_p = ROOT / "reports" / "phase3" / "tables" / f"{Path(t_rel).name}.md"
        return md_table_to_html(md_p, cap, wide=wide)

    body_raw = re.sub(r"\\input\{([^}]+)\}", lambda m: f"\n\n{_replace_table(m)}\n\n", body_raw)

    eq_num = 0

    def _replace_eq(m: re.Match[str]) -> str:
        nonlocal eq_num
        eq_num += 1
        eq_html = render_math(m.group(1))
        return f'\n\n<div class="eq-row"><span class="eq-body math">{eq_html}</span><span class="eq-num">({eq_num})</span></div>\n\n'

    body_raw = re.sub(r"\\begin\{equation\}(.*?)\\end\{equation\}", _replace_eq, body_raw, flags=re.S)

    def _replace_list(m: re.Match[str]) -> str:
        tag = "ol" if m.group(1) == "enumerate" else "ul"
        items = re.split(r"\\item\s+", m.group(2).strip())[1:]
        li_html = "".join(f"<li>{tex_inline_to_html(it.strip())}</li>" for it in items)
        return f"\n\n<{tag}>{li_html}</{tag}>\n\n"

    body_raw = re.sub(r"\\begin\{(enumerate|itemize)\}(.*?)\\end\{\1\}", _replace_list, body_raw, flags=re.S)

    sec_idx = 0
    sub_idx = 0
    romans = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI", "XII", "XIII", "XIV", "XV"]

    def _replace_sec(m: re.Match[str]) -> str:
        nonlocal sec_idx, sub_idx
        title = tex_inline_to_html(m.group(1))
        r = romans[sec_idx] if sec_idx < len(romans) else str(sec_idx + 1)
        sec_idx += 1
        sub_idx = 0
        return f"\n\n<h2>{r}. {title.upper()}</h2>\n\n"

    def _replace_sub(m: re.Match[str]) -> str:
        nonlocal sub_idx
        title = tex_inline_to_html(m.group(1))
        letter = chr(ord("A") + sub_idx)
        sub_idx += 1
        return f"\n\n<h3>{letter}. <i>{title}</i></h3>\n\n"

    body_raw = re.sub(r"\\section\{([^}]+)\}", _replace_sec, body_raw)
    body_raw = re.sub(r"\\subsection\{([^}]+)\}", _replace_sub, body_raw)

    chunks = [c.strip() for c in re.split(r"\n\s*\n", body_raw) if c.strip()]
    rendered_chunks = []
    for ch in chunks:
        if re.match(r"^<(div|h2|h3|ol|ul)\b", ch):
            rendered_chunks.append(ch)
        else:
            rendered_chunks.append(f"<p>{tex_inline_to_html(ch)}</p>")

    refs_html = ["<h2>REFERENCES</h2>", '<div class="refs">']
    for k, num in sorted(cite_map.items(), key=lambda kv: kv[1]):
        if k in bib:
            refs_html.append(f"<p>{format_bib_item(num, bib[k])}</p>")
    refs_html.append("</div>")

    full_html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>NEURALIS IEEE Conference Paper</title>
<style>
@page {{ size: letter; margin: 0.70in 0.62in 0.76in 0.62in; }}
body {{ font-family: "Times New Roman", Georgia, serif; font-size: 9.5pt; line-height: 1.24; color: #111; margin: 0; padding: 0; }}
.header {{ text-align: center; margin-bottom: 11pt; border-bottom: 1px solid #cbd5e1; padding-bottom: 7pt; }}
.title {{ font-size: 18pt; font-weight: bold; line-height: 1.15; margin-bottom: 7pt; }}
.authors {{ font-size: 10pt; margin-bottom: 4pt; }}
.affil {{ font-size: 8.6pt; color: #333; font-style: italic; }}
.two-col {{ column-count: 2; column-gap: 0.22in; text-align: justify; }}
.abstract-box {{ font-size: 8.8pt; line-height: 1.22; margin-bottom: 7pt; text-align: justify; }}
.keywords {{ font-size: 8.6pt; margin-bottom: 9pt; text-align: justify; }}
h2 {{ font-size: 10pt; font-weight: bold; text-align: center; margin: 9pt 0 4pt 0; break-after: avoid; }}
h3 {{ font-size: 9.5pt; font-weight: normal; margin: 6pt 0 3pt 0; break-after: avoid; }}
p {{ margin: 0 0 4.5pt 0; text-indent: 1em; }}
ol, ul {{ margin: 3pt 0 5pt 0; padding-left: 14pt; }}
li {{ margin-bottom: 2.5pt; }}
code {{ font-family: "Consolas", monospace; font-size: 8.2pt; }}
.math {{ font-style: italic; }}
.math .rm {{ font-style: normal; }}
.frac {{ display: inline-flex; flex-direction: column; vertical-align: middle; text-align: center; font-size: 85%; margin: 0 2pt; }}
.frac .num {{ border-bottom: 0.6pt solid #111; padding: 0 2pt; }}
.frac .den {{ padding: 0 2pt; }}
.eq-row {{ display: flex; justify-content: space-between; align-items: center; margin: 5pt 0; break-inside: avoid; }}
.eq-body {{ margin: 0 auto; }}
.eq-num {{ font-size: 9pt; }}
.fig-block {{ margin: 7pt 0; text-align: center; break-inside: avoid; }}
.fig-block.wide {{ column-span: all; margin: 8pt 0; }}
.fig-block img {{ max-width: 100%; height: auto; border: 1px solid #e2e8f0; }}
.fig-cap {{ font-size: 8pt; text-align: justify; margin-top: 3pt; color: #1e293b; }}
.table-block {{ margin: 7pt 0; break-inside: avoid; }}
.table-block.wide {{ column-span: all; margin: 8pt 0; }}
.table-cap {{ font-size: 8pt; font-weight: bold; text-align: center; margin-bottom: 3pt; }}
table {{ width: 100%; border-collapse: collapse; font-size: 7.3pt; line-height: 1.15; }}
th, td {{ border-top: 0.6pt solid #334155; border-bottom: 0.6pt solid #334155; padding: 2.1pt 3.2pt; text-align: left; vertical-align: top; }}
th {{ background: #f8fafc; font-weight: bold; border-top: 1.2pt solid #0f172a; border-bottom: 1pt solid #0f172a; }}
.refs p {{ font-size: 7.9pt; line-height: 1.16; text-indent: 0; margin-bottom: 3pt; }}
</style>
</head>
<body>
<div class="header">
  <div class="title">NEURALIS: A Lightweight Multi-Scale Attention-Based Deep Learning Framework for EEG Motor Imagery Classification</div>
  <div class="authors">N. Naveesh<sup>*</sup>, R. Sudha Sree, V. Tejeswi, V. HariPriya, and Veena Talasila (Guide)</div>
  <div class="affil">Department of Computer Science and Engineering (Artificial Intelligence and Machine Learning)<br>
  Seshadri Rao Gudlavalleru Engineering College, Gudlavalleru, Andhra Pradesh, India<br>
  <sup>*</sup>Corresponding Author Email Placeholder: [corresponding-email@institution.edu] (Co-author &amp; Guide Email Placeholders Retained)</div>
</div>
<div class="two-col">
  <div class="abstract-box"><b><i>Abstract</i>&mdash;</b>{abstract_html}</div>
  <div class="keywords"><b><i>Index Terms</i>&mdash;</b>{keywords_html}</div>
  {''.join(rendered_chunks)}
  {''.join(refs_html)}
</div>
</body>
</html>"""
    HTML_PATH.write_text(full_html, encoding="utf-8")


def main() -> None:
    convert_tex_to_html()
    browser = next((p for p in EDGE_CANDIDATES if p.exists()), None)
    if browser is None:
        raise RuntimeError("No Chromium/Edge executable found to compile PDF.")
    cmd = [
        str(browser),
        "--headless",
        "--disable-gpu",
        "--no-pdf-header-footer",
        f"--print-to-pdf={PDF_PATH}",
        HTML_PATH.resolve().as_uri(),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0 or not PDF_PATH.exists():
        raise RuntimeError(f"PDF compilation failed: {res.stderr}")
    HTML_PATH.unlink(missing_ok=True)
    print(f"Compiled IEEE two-column PDF -> {PDF_PATH} ({PDF_PATH.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
