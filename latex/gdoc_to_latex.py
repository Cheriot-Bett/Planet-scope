"""Convert the manuscript Google Doc (read_doc JSON saved as gdoc.json) to main.tex in an AAAI-like two-column layout
(the format of the RiverScope paper, arXiv 2509.02451). Figures come from ../outputs/figures (copied to figures/),
matched to captions by figure number. Compile with XeLaTeX or Tectonic: `tectonic main.tex`.
Re-run after editing the Doc: save a fresh read_doc result to gdoc.json, then `python3 gdoc_to_latex.py`."""
import json, re, shutil
from pathlib import Path
AUTHOR = "Dennis Cheruiyot"   # byline under the title in the Doc; skipped as body text below
HERE = Path(__file__).resolve().parent; FIGSRC = HERE.parent / "outputs/figures"
FIGS = {"1": "fig1_study_area.png", "2": "fig_example_masks.png", "3": "fig_illinta_validation.png", "4": "fig_shansha_photo_ndwi_labelled.png",
        "5": "fig4_shansha_wide.png", "6": "fig_shansha_riverscope_labelled.png", "7": "fig_storage_timeseries.png", "8": "fig_swot_test.png",
        "9": "fig_s2_confirm.png", "10": "fig8_measured_icesat2.png", "11": "fig10_method_matrix.png",
        "A1": "fig_icesat2_profiles.png", "A2": "fig_swot_swaths_somaliland.png", "A3": "fig_biyo_rehab.png", "A4": "fig_explain_occlusion.png"}
# Figures are set one column wide, as in the RiverScope paper; max height as a fraction of the text height (default 0.45).
# Figures listed in WIDE span both columns.
SIZE = {"fig_storage_timeseries.png": 0.62, "fig_s2_confirm.png": 0.55, "fig_example_masks.png": 0.5}
WIDE = set()
EQ = {"NDWI = (Green": r"\mathrm{NDWI}=\frac{\mathrm{Green}-\mathrm{NIR}}{\mathrm{Green}+\mathrm{NIR}}",
      "relative NDWI =": r"\begin{split}\text{relative NDWI}&=\mathrm{NDWI}(\text{pixel})-\operatorname{median}\mathrm{NDWI}(\text{soil ring})\\&\quad\text{(ring 250--700 m from the dam, same scene)}\end{split}",
      "S = 0.5p": r"\begin{split}S&=0.5\,p+0.5\,r,\\ r&=\min\!\Big(\max\!\Big(\tfrac{\text{relative NDWI}}{0.3},\,0\Big),\,1\Big)\end{split}",
      "ST = max": r"\begin{split}S_T&=\max(S,\,t),\\ t&=\min\!\Big(\max\!\Big(0.5-\tfrac{\mathrm{NDVI}}{0.2},\,0\Big),\,1\Big),\\ \mathrm{NDVI}&=\tfrac{\mathrm{NIR}-\mathrm{red}}{\mathrm{NIR}+\mathrm{red}}\end{split}",
      "F(k) =": r"k^{*}=\arg\max_{k}\sum_{i=1}^{k}\big(S_{T,i}-0.5\big),\qquad A=9\,k^{*}\ \mathrm{m}^2",
      "h = (Lw": r"h=\frac{L_w-L_b}{2s}",
      "V = h/6": r"V=\frac{h}{6}\left(L_w W_b+L_b W_w+2\,(L_b W_b+L_w W_w)\right)"}
MATH = {"≥": r"$\geq$", "≤": r"$\leq$", "≈": r"$\approx$", "±": r"$\pm$", "×": r"$\times$", "÷": r"$\div$", "−": r"$-$",
        "ρ": r"$\rho$", "σ": r"$\sigma$", "Δ": r"$\Delta$", "√": r"$\surd$", "≠": r"$\neq$", "→": r"$\rightarrow$", "∼": r"$\sim$", "·": r"$\cdot$"}
SUP = dict(zip("⁰¹²³⁴⁵⁶⁷⁸⁹⁻", "0123456789-"))
def esc(s):
    s = s.replace("\\", "\x00").replace("\u000b", " ")
    s = re.sub("[⁰¹²³⁴⁵⁶⁷⁸⁹⁻]+", lambda m: "\x01" + "".join(SUP[c] for c in m.group(0)) + "\x02", s)
    for a, b in [("&", r"\&"), ("%", r"\%"), ("$", r"\$"), ("#", r"\#"), ("_", r"\_"), ("{", r"\{"), ("}", r"\}"), ("~", r"\textasciitilde{}"), ("^", r"\^{}")]:
        s = s.replace(a, b)
    s = s.replace("\x00", r"\textbackslash{}")
    for a, b in MATH.items(): s = s.replace(a, b)
    s = re.sub(r"\\\^\{\}([0-9.]+)", r"\\textsuperscript{\1}", s)
    s = s.replace("\x01", r"\textsuperscript{").replace("\x02", "}").replace(r"\textsuperscript{-", r"\textsuperscript{$-$")
    return s
def runs(p):
    out = []
    for e in p.get("elements", []):
        tr = e.get("textRun")
        if not tr: continue
        t = tr["content"].replace("\n", ""); st = tr.get("textStyle", {})
        if not t: continue
        x = esc(t)
        if st.get("baselineOffset") == "SUPERSCRIPT": x = r"\textsuperscript{" + x + "}"
        if st.get("baselineOffset") == "SUBSCRIPT": x = r"\textsubscript{" + x + "}"
        if st.get("italic"): x = r"\textit{" + x + "}"
        if st.get("bold"): x = r"\textbf{" + x + "}"
        if st.get("link", {}).get("url"): x = r"\href{" + st["link"]["url"].replace("%", r"\%").replace("#", r"\#") + "}{" + x + "}"
        out.append(x)
    s = "".join(out)
    s = re.sub(r"\\textbf\{([^{}]*)\}\\textbf\{", r"\\textbf{\1", s)
    return re.sub(r"\[TO DO:(.*?)\]", lambda m: r"\todo{TO DO:" + m.group(1) + "}", s)
def plain(p): return "".join(e.get("textRun", {}).get("content", "") for e in p.get("elements", [])).strip()
def cell_text(c): return " ".join(runs(el["paragraph"]) for el in c["content"] if "paragraph" in el).strip()
d = json.load(open(HERE / "gdoc.json")); d = d.get("content", d)
body = d["tabs"][0]["documentTab"]["body"]["content"]
next_fig = None; cap_open = None; cap_key = None
L = []; pending_table_cap = None; in_abs = False; in_refs = False; in_list = False; appendix = False
def close_list():
    global in_list
    if in_list: L.append(r"\end{itemize}"); in_list = False
for el in body:
    if "table" in el:
        close_list(); t = el["table"]; rows = [[cell_text(c) for c in r["tableCells"]] for r in t["tableRows"]]
        rows = [r for r in rows if any(x.strip() for x in r)]
        n = len(rows[0]); wide = n >= 5
        cap, lab = pending_table_cap or ("", "")
        spec = "@{}l" + "X" * (n - 1) + "@{}" if wide else "@{}" + "X" * n + "@{}"
        env = "table*" if wide else "table"
        L += [rf"\begin{{{env}}}[t]", r"\centering\footnotesize", rf"\caption{{{cap}}}\label{{tab:{lab}}}",
              r"\begin{tabularx}{" + (r"\textwidth" if wide else r"\columnwidth") + "}{" + spec + "}", r"\toprule"]
        for i, r in enumerate(rows):
            L.append(" & ".join(r) + r" \\")
            if i == 0: L.append(r"\midrule")
        L += [r"\bottomrule", r"\end{tabularx}", rf"\end{{{env}}}", ""]
        pending_table_cap = None; continue
    if "paragraph" not in el: continue
    p = el["paragraph"]; sty = p["paragraphStyle"].get("namedStyleType"); txt = plain(p)
    if any("inlineObjectElement" in e for e in p.get("elements", [])): continue   # images: placed from the caption
    if txt.strip() == AUTHOR: continue   # byline: printed by \maketitle
    if sty == "HEADING_1": L.append(r"\title{" + esc(txt.strip("*")) + "}"); L.append(r"\author{" + AUTHOR + "}"); L.append(r"\begin{document}\maketitle"); continue
    if sty in ("HEADING_2", "HEADING_3"):
        close_list()
        if in_abs: L.append(r"\end{abstract}"); in_abs = False
        if in_refs: L.append(r"\end{refs}"); in_refs = False
        if txt == "Abstract": L.append(r"\begin{abstract}"); in_abs = True; continue
        if txt == "References": L.append(r"\clearpage\section*{References}"); L.append(r"\begin{refs}"); in_refs = True; continue
        if txt == "Appendix":
            L += [r"\clearpage", r"\appendix", r"\section*{Appendix}", r"\setcounter{figure}{0}\renewcommand{\thefigure}{A\arabic{figure}}",
                  r"\setcounter{table}{0}\renewcommand{\thetable}{A\arabic{table}}", r"\setcounter{subsection}{0}\renewcommand{\thesubsection}{A.\arabic{subsection}}"]
            appendix = True; continue
        name = re.sub(r"^(\d+(\.\d+)?|A\.\d+)\s+", "", txt)
        num = re.match(r"^(\d+(\.\d+)?|A\.\d+)\s+", txt)
        cmd = r"\section" if sty == "HEADING_2" else r"\subsection"
        L.append(cmd + ("" if num else "*") + "{" + esc(name) + "}"); continue
    if not txt: continue
    mi = re.match(r"^\[INSERT IMAGE: outputs/figures/(.+?)\]$", txt)
    if mi: next_fig = mi.group(1); continue
    if cap_open is not None:   # caption split over two paragraphs in the Doc
        L[cap_open] = L[cap_open][:-len(r"}\label{fig:" + cap_key + "}")] + " " + runs(p) + r"}\label{fig:" + cap_key + "}"
        cap_open = None; continue
    m = re.match(r"^Figure (A?\d+)\.\s*", txt)
    if m:
        close_list(); k = m.group(1); cap = runs(p); cap = re.sub(r"^\\textbf\{Figure " + k + r"\.\s*\}\s*", "", cap)
        cap = re.sub(r"^\\textbf\{Figure " + k + r"\.\}\s*", "", cap)
        fn = next_fig or FIGS[k]; next_fig = None
        shutil.copy(FIGSRC / fn, HERE / "figures" / fn)
        hgt = SIZE.get(fn, 0.45); env = "figure*" if fn in WIDE else "figure"; wd = r"\textwidth" if fn in WIDE else r"\columnwidth"
        L += [rf"\begin{{{env}}}[tbp]", r"\centering", rf"\includegraphics[width={wd},height={hgt}\textheight,keepaspectratio]{{figures/{fn}}}",
              rf"\caption{{{cap}}}\label{{fig:{k}}}", rf"\end{{{env}}}", ""]
        if not txt.rstrip().endswith("."): cap_open, cap_key = len(L) - 3, k
        continue
    m = re.match(r"^Table (A?\d+)\.\s*", txt)
    if m:
        k = m.group(1); cap = runs(p); cap = re.sub(r"^\\textbf\{Table " + k + r"\.\s*\}\s*", "", cap)
        pending_table_cap = (cap, k); continue
    eq = next((v for kk, v in EQ.items() if txt.strip("*").startswith(kk)), None)
    if eq: close_list(); L.append(r"\begin{equation}" + eq + r"\end{equation}"); continue
    if "bullet" in p:
        if not in_list: L.append(r"\begin{itemize}"); in_list = True
        L.append(r"\item " + runs(p)); continue
    close_list()
    L.append((r"\item " if in_refs else "") + runs(p)); L.append("" if not in_refs else "")
close_list()
if in_refs: L.append(r"\end{refs}")
PRE = r"""\documentclass[letterpaper,10pt,twocolumn]{article}
% Layout modelled on the AAAI-26 style used by the RiverScope paper (arXiv 2509.02451): Times, two columns, US Letter.
\usepackage[letterpaper,top=0.75in,bottom=1in,left=0.75in,right=0.75in,columnsep=0.33in]{geometry}
\usepackage{fontspec}\setmainfont{TeX Gyre Termes}
\usepackage{amsmath,graphicx,booktabs,tabularx,xcolor,caption,titlesec,enumitem}
\usepackage[hidelinks]{hyperref}
\captionsetup{font=small,labelfont=bf,labelsep=period}
\renewcommand{\tabularxcolumn}[1]{>{\raggedright\arraybackslash}p{#1}}
\titleformat{\section}{\centering\large\bfseries}{\thesection}{0.6em}{}
\titleformat{\subsection}{\normalsize\bfseries}{\thesubsection}{0.5em}{}
\titlespacing*{\section}{0pt}{1.2ex}{0.8ex}\titlespacing*{\subsection}{0pt}{1ex}{0.5ex}
\renewcommand{\dbltopfraction}{0.95}\renewcommand{\dblfloatpagefraction}{0.9}\renewcommand{\floatpagefraction}{0.9}\setcounter{dbltopnumber}{2}\renewcommand{\topfraction}{0.9}\renewcommand{\textfraction}{0.07}
\clubpenalties 3 10000 10000 0 \widowpenalties 2 10000 0 % never leave the first one or two lines of a paragraph (e.g. a run-in heading) at a column foot, or one last line at a column top
\newcommand{\todo}[1]{\textcolor{red}{[#1]}}
\newenvironment{refs}{\small\begin{list}{}{\leftmargin=1.2em\itemindent=-1.2em\itemsep=2pt\parsep=0pt}}{\end{list}}
\renewenvironment{abstract}{\begin{center}\bfseries Abstract\end{center}\small\leftskip=1em\rightskip=1em}{\par\medskip}
\setlength{\parindent}{1em}\setlength{\parskip}{0pt}
\makeatletter\renewcommand{\maketitle}{\twocolumn[{\centering{\LARGE\bfseries\@title\par}\vspace{1em}{\large\@author\par}\vspace{1.5em}}]}\makeatother
"""
# Figure 1 (study area): a full-width float can only appear on a later page than where it is defined, so define it at the
# start of Section 2 to make it print beside Section 3 (Study Sites) instead of drifting into Methods.
i1 = next((i for i, x in enumerate(L) if x.startswith(r"\caption{") and x.endswith(r"\label{fig:1}")), None)
if i1 is not None and L[i1 - 3].startswith(r"\begin{figure*}"):
    blk = L[i1 - 3:i1 + 2]; del L[i1 - 3:i1 + 2]
    j = next(i for i, x in enumerate(L) if x.startswith(r"\section{Related Work}"))
    L[j + 1:j + 1] = blk
src = PRE + "\n".join(L) + "\n\\end{document}\n"
(HERE / "main.tex").write_text(src)
print("wrote", HERE / "main.tex", len(src.split()), "tokens;", len(list((HERE / "figures").glob("*.png"))), "figures")
