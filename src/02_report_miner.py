import argparse
import csv
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd


# -----------------------------
# 1) Config: disease lexicon
# -----------------------------
# Start with a strong “thoracic + common CXR” set.
# You will expand this later using discovered_terms.csv.
DISEASE_LEXICON: Dict[str, List[str]] = {
    # Canonical label : list of matching phrases (lowercase)
    "pneumonia": ["pneumonia", "bronchopneumonia"],
    "consolidation": ["consolidation", "airspace consolidation", "airspace disease"],
    "atelectasis": ["atelectasis", "subsegmental atelectasis", "collapse"],
    "edema": ["pulmonary edema", "edema", "interstitial edema"],
    "effusion": ["pleural effusion", "effusion"],
    "pneumothorax": ["pneumothorax"],
    "cardiomegaly": ["cardiomegaly", "enlarged heart", "cardiac enlargement"],
    "enlarged_cardiomediastinum": ["enlarged cardiomediastinum", "mediastinal widening"],
    "lung_opacity": ["lung opacity", "airspace opacity", "opacity", "opacities"],
    "fracture": ["fracture", "rib fracture", "clavicle fracture"],
    "nodule_mass": ["nodule", "nodular", "mass", "lesion"],
    "emphysema_copd": ["emphysema", "copd", "hyperinflation"],
    "fibrosis": ["fibrosis", "fibrotic", "scarring"],
    "pleural_thickening": ["pleural thickening"],
    "hiatal_hernia": ["hiatal hernia"],
    "calcification": ["calcification", "calcified"],
    "support_devices": [
        "endotracheal tube", "central venous catheter", "picc", "chest tube",
        "nasogastric tube", "swan-ganz", "pacemaker", "sternotomy wires"
    ],

    # “Normal” is special: detected via phrases rather than disease mentions.
    "normal": [
        "no acute cardiopulmonary abnormality",
        "no acute cardiopulmonary process",
        "no acute intrathoracic process",
        "no acute disease",
        "no acute pulmonary process",
        "lungs are clear",
        "no focal consolidation, effusion, or pneumothorax",
    ],
}

NEGATION_CUES = [
    "no", "without", "absent", "negative for", "free of", "rule out", "ruled out",
    "not seen", "no evidence of", "neither", "deny", "denies"
]

UNCERTAINTY_CUES = [
    "possible", "may represent", "could represent", "cannot exclude", "can't exclude",
    "suggests", "suspected", "likely", "question", "equivocal", "probable"
]


# -----------------------------
# 2) Helpers: section parsing
# -----------------------------
SECTION_HEADERS = ["impression", "findings", "indication", "technique", "comparison"]

def normalize_text(t: str) -> str:
    t = t.replace("\r", "\n")
    t = re.sub(r"[ \t]+", " ", t)
    t = re.sub(r"\n{3,}", "\n\n", t)
    return t.strip()

def extract_section(text: str, section_name: str) -> Optional[str]:
    """
    Extract a section block like 'IMPRESSION:' or 'FINDINGS:'.
    Returns None if not found.
    """
    text_l = text.lower()
    # Find header position
    pat = re.compile(rf"\b{re.escape(section_name.lower())}\s*:\s*", re.IGNORECASE)
    m = pat.search(text)
    if not m:
        return None
    start = m.end()

    # Find next section header after start
    next_pos = None
    for hdr in SECTION_HEADERS:
        if hdr.lower() == section_name.lower():
            continue
        pat2 = re.compile(rf"\b{re.escape(hdr)}\s*:\s*", re.IGNORECASE)
        m2 = pat2.search(text, pos=start)
        if m2:
            if next_pos is None or m2.start() < next_pos:
                next_pos = m2.start()

    section_text = text[start: next_pos].strip() if next_pos else text[start:].strip()
    return section_text if section_text else None

def pick_label_text(full_text: str) -> str:
    """
    Use IMPRESSION first (best), then FINDINGS, else full.
    """
    imp = extract_section(full_text, "IMPRESSION")
    if imp:
        return imp
    fin = extract_section(full_text, "FINDINGS")
    if fin:
        return fin
    return full_text


# -----------------------------
# 3) Negation / uncertainty rules
# -----------------------------
def window_contains_cue(text: str, start: int, end: int, cues: List[str], window: int = 60) -> bool:
    """
    Look for cue words in a character window before the match.
    """
    left = max(0, start - window)
    context = text[left:start].lower()
    return any(cue in context for cue in cues)

def classify_mention(text: str, match_span: Tuple[int, int]) -> int:
    """
    3-state classification:
      1 present
      0 absent (negated)
     -1 uncertain
    Priority: negation > uncertainty > present
    """
    s, e = match_span
    # If uncertainty is near, mark uncertain unless negated
    neg = window_contains_cue(text, s, e, NEGATION_CUES, window=80)
    unc = window_contains_cue(text, s, e, UNCERTAINTY_CUES, window=80)
    if neg:
        return 0
    if unc:
        return -1
    return 1


# -----------------------------
# 4) Label extraction per report
# -----------------------------
@dataclass
class ReportResult:
    subject_id: Optional[str]
    study_id: Optional[str]
    report_path: str
    used_text_source: str  # impression/findings/full
    labels: Dict[str, int]

SUBJECT_RE = re.compile(r"\bp(\d+)\b", re.IGNORECASE)
STUDY_RE = re.compile(r"\bs(\d+)\b", re.IGNORECASE)

def infer_study_id_from_path(p: Path):
    s = str(p).replace("\\", "/")
    m = re.search(r"/(s\d+)\.txt$", s)
    return m.group(1) if m else None


def extract_labels_from_text(label_text: str) -> Dict[str, int]:
    t = label_text.lower()

    out: Dict[str, int] = {}
    # Initialize unknown (-2) and then resolve
    # We'll store only diseases we care about in DISEASE_LEXICON.
    for disease, phrases in DISEASE_LEXICON.items():
        # normal handled like any other phrase match (but later we can refine)
        best_state = None  # None, 1, 0, -1

        for phrase in phrases:
            for m in re.finditer(re.escape(phrase), t):
                state = classify_mention(t, (m.start(), m.end()))
                # Resolve conflicts: present beats uncertain, uncertain beats absent? Actually negation beats all.
                # We'll use precedence: 0 (negated) is strongest if ALL mentions are negated; if any present => present.
                # Practical rule: if any present => 1; else if any uncertain => -1; else if any negated => 0.
                if best_state is None:
                    best_state = state
                else:
                    if state == 1:
                        best_state = 1
                    elif state == -1 and best_state != 1:
                        best_state = -1
                    elif state == 0 and best_state not in (1, -1):
                        best_state = 0

        # If no mentions, set blank as NaN later; for now use 2 (unmentioned)
        out[disease] = best_state if best_state is not None else 2

    return out

def refine_normal_rule(labels: Dict[str, int]) -> Dict[str, int]:
    """
    Make 'normal' stricter:
    - normal=1 only if normal phrase present AND major pathologies not present (1)
    - if normal phrase negated/uncertain, keep as is
    """
    normal_state = labels.get("normal", 2)
    if normal_state != 1:
        return labels

    major = ["pneumonia", "consolidation", "edema", "effusion", "pneumothorax", "lung_opacity"]
    if any(labels.get(d, 2) == 1 for d in major):
        labels["normal"] = 0  # conflict => not normal
    return labels

def process_report_file(report_path: Path) -> ReportResult:
    raw = report_path.read_text(encoding="utf-8", errors="ignore")
    full = normalize_text(raw)

    imp = extract_section(full, "IMPRESSION")
    fin = extract_section(full, "FINDINGS")

    if imp and imp.strip():
        label_text = imp
        source = "impression"
    elif fin and fin.strip():
        label_text = fin
        source = "findings"
    else:
        label_text = full
        source = "full"

    study = infer_study_id_from_path(report_path)
    subj = None  # will be resolved via metadata later

    labels = extract_labels_from_text(label_text)
    labels = refine_normal_rule(labels)

    return ReportResult(
        subject_id=subj,
        study_id=study,
        report_path=str(report_path),
        used_text_source=source,
        labels=labels,
    )


# -----------------------------
# 5) Discovery: surface new terms
# -----------------------------
TERM_STOPWORDS = set([
    "the", "and", "or", "of", "to", "a", "in", "is", "are", "with", "for", "on",
    "no", "without", "not", "seen", "there", "this", "that", "again", "normal",
    "mild", "moderate", "severe", "left", "right", "bilateral", "frontal", "portable"
])

def discover_candidate_terms(text: str) -> List[str]:
    """
    Lightweight discovery: extract clinically-looking multiword phrases.
    This is NOT perfect NLP; it's a good “inventory” builder.
    """
    t = text.lower()
    t = re.sub(r"[^a-z0-9\s\-]", " ", t)
    t = re.sub(r"\s+", " ", t).strip()

    tokens = t.split()
    candidates = []
    # collect 2-4 grams with medical-ish suffixes or known keywords
    keywords = {"effusion", "edema", "pneumothorax", "atelectasis", "pneumonia",
                "opacity", "consolidation", "fibrosis", "emphysema", "fracture", "nodule", "mass"}

    for n in (2, 3, 4):
        for i in range(len(tokens) - n + 1):
            ng = tokens[i:i+n]
            if any(w in TERM_STOPWORDS for w in ng):
                continue
            phrase = " ".join(ng)
            # Heuristics: contains a keyword or looks medical
            if any(k in phrase for k in keywords):
                candidates.append(phrase)
            elif any(w.endswith(("itis", "oma", "osis", "emia", "tion")) for w in ng):
                candidates.append(phrase)

    return candidates


# -----------------------------
# 6) Main runner
# -----------------------------
def find_all_report_files(reports_root: Path) -> List[Path]:
    # Mimic reports are typically .txt files under pXX/p########/s########.txt
    return sorted(reports_root.rglob("s*.txt"))

def load_metadata(metadata_csv: Optional[Path]) -> Optional[pd.DataFrame]:
    if metadata_csv is None or not metadata_csv.exists():
        return None
    df = pd.read_csv(metadata_csv)
    return df

def ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reports_root", type=str, required=True, help="Root path to mimic-cxr-reports/files")
    ap.add_argument("--metadata_csv", type=str, default=None, help="Optional metadata.csv")
    ap.add_argument("--out_dir", type=str, default="outputs/labels", help="Output directory")
    ap.add_argument("--max_reports", type=int, default=0, help="For quick tests; 0 = all")
    args = ap.parse_args()

    reports_root = Path(args.reports_root)
    out_dir = Path(args.out_dir)
    ensure_dir(out_dir)

    report_files = find_all_report_files(reports_root)
    if args.max_reports and args.max_reports > 0:
        report_files = report_files[: args.max_reports]

    # Process reports
    rows = []
    discovered_counter: Dict[str, int] = {}

    for rp in report_files:
        rr = process_report_file(rp)

        # Discovery step uses the same chosen section text
        raw = rp.read_text(encoding="utf-8", errors="ignore")
        full = normalize_text(raw)
        label_text = pick_label_text(full)
        for term in discover_candidate_terms(label_text):
            discovered_counter[term] = discovered_counter.get(term, 0) + 1

        row = {
            "subject_id": rr.subject_id,
            "study_id": rr.study_id,
            "report_path": rr.report_path,
            "text_source": rr.used_text_source,
        }
        # Convert unmentioned=2 -> empty (NaN later)
        for d, v in rr.labels.items():
            row[d] = (None if v == 2 else v)
        rows.append(row)

    labels_df = pd.DataFrame(rows)

    # Save labels_by_study.csv
    labels_path = out_dir / "labels_by_study.csv"
    labels_df.to_csv(labels_path, index=False)

    # Frequency table
    freq_rows = []
    for d in DISEASE_LEXICON.keys():
        col = labels_df[d]
        present = int((col == 1).sum())
        absent = int((col == 0).sum())
        uncertain = int((col == -1).sum())
        mentioned = int(col.notna().sum())
        freq_rows.append({
            "disease": d,
            "mentioned": mentioned,
            "present": present,
            "absent": absent,
            "uncertain": uncertain,
            "present_rate_among_mentioned": (present / mentioned) if mentioned else 0.0
        })

    freq_df = pd.DataFrame(freq_rows).sort_values(by="present", ascending=False)
    freq_path = out_dir / "disease_frequency.csv"
    freq_df.to_csv(freq_path, index=False)

    # Discovered terms (top)
    disc = sorted(discovered_counter.items(), key=lambda x: x[1], reverse=True)
    disc_df = pd.DataFrame(disc, columns=["term", "count"])
    disc_path = out_dir / "discovered_terms.csv"
    disc_df.to_csv(disc_path, index=False)

    print(f"[OK] Processed reports: {len(report_files)}")
    print(f"[OK] Wrote: {labels_path}")
    print(f"[OK] Wrote: {freq_path}")
    print(f"[OK] Wrote: {disc_path}")


if __name__ == "__main__":
    main()
