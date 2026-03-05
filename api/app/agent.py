import os
import re
import json
import unicodedata
from urllib.parse import urlparse
from tavily import TavilyClient

from app.ollama_client import embed_text, generate
from app.weaviate_client import search_similar, list_section_chunks, list_all_chunks
from app.tool_descriptions import TOOL_DESCRIPTIONS_TEXT

TAVILY_API_KEY = os.getenv("TAVILY_API_KEY", "")
WEB_SOURCE_DOMAINS = os.getenv(
    "WEB_SOURCE_DOMAINS",
    "formula1.com,fia.com,bigdataf1.com",
)
RAG_SCOPE_GUARD_MSG = "I only have FIA 2026 regulations in the indexed PDFs."
RAG_NO_EVIDENCE_MSG = "I couldn't find a clear answer in the indexed FIA 2026 PDFs for that phrasing."
LOW_TRUST_WEB_DOMAINS = {
    "reddit.com",
    "facebook.com",
    "instagram.com",
    "x.com",
    "twitter.com",
    "tiktok.com",
    "threads.com",
    "youtube.com",
    "youtu.be",
    "substack.com",
}
OFFICIAL_PRIORITY_DOMAINS = ["formula1.com", "fia.com", "f1.com"]
HIGH_TRUST_WEB_DOMAINS = {
    "formula1.com",
    "fia.com",
    "f1.com",
    "motorsport.com",
    "autosport.com",
    "apnews.com",
    "bbc.com",
    "espn.com",
    "racefans.net",
    "racingnews365.com",
}


def _tokens(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def _lexical_candidates(question: str, section_hint: str | None = None, limit: int = 20) -> list[dict]:
    q_tokens = [t for t in _tokens(question) if len(t) >= 5 and t not in {"which", "about", "their"}]
    if not q_tokens:
        return []
    ql = question.lower()
    if section_hint:
        rows = list_section_chunks(section_hint, limit=2000)
    else:
        rows = list_all_chunks(limit_per_section=1200)
    scored: list[tuple[int, dict]] = []
    for row in rows:
        text = (row.get("text", "") or "").lower()
        if "factory" in ql and "shutdown" in ql and not ("factory" in text and "shutdown" in text):
            continue
        score = sum(1 for t in q_tokens if t in text)
        if score >= 2:
            m = dict(row)
            m["_additional"] = {"distance": max(0.03, 0.35 - (score * 0.04))}
            scored.append((score, m))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [m for _, m in scored[:limit]]


def _distance_of(match: dict) -> float:
    add = match.get("_additional") or {}
    if not isinstance(add, dict):
        return 1.0
    try:
        return float(add.get("distance", 1.0))
    except Exception:
        return 1.0


def _is_regulation_query(question: str) -> bool:
    q = question.lower()
    keywords = [
        "regulation",
        "rule",
        "legal",
        "legality",
        "section ",
        "article ",
        "fia",
        "technical",
        "sporting",
        "financial",
        "operational",
        "factory shutdown",
        "shutdown period",
        "parc ferme",
        "curfew",
        "appendix",
    ]
    return any(k in q for k in keywords)


def _has_non_2026_regulation_year(question: str) -> bool:
    years = {int(y) for y in re.findall(r"\b(20\d{2})\b", question)}
    if not years:
        return False
    return all(y != 2026 for y in years)


def _extract_section_hint(question: str) -> str | None:
    m = re.search(r"\bsection\s+([a-f])\b", question.lower())
    if not m:
        m = re.search(r"\barticle\s+([a-f])\d+", question.lower())
    if not m:
        m = re.search(r"\b([a-f])\d+\.\d+(?:\.\d+)?\b", question.lower())
    if not m:
        lowered = question.lower()
        operational_terms = [
            "factory shutdown",
            "shutdown period",
            "curfew",
            "operational",
            "aerodynamic testing restriction",
        ]
        sporting_terms = [
            "parc ferme",
            "starting grid",
            "sprint",
            "formation lap",
            "race suspension",
        ]
        if any(t in lowered for t in operational_terms):
            return "F"
        if any(t in lowered for t in sporting_terms):
            return "B"
        technical_terms = [
            "rear wing",
            "front wing",
            "floor",
            "aero",
            "aerodynamic",
            "technical",
            "legal",
            "legality",
            "car setup",
            "chassis",
            "power unit",
        ]
        if any(t in lowered for t in technical_terms):
            return "C"
        return None
    return m.group(1).upper()


def _has_article_ref(text: str, article_ref: str) -> bool:
    if not text or not article_ref:
        return False
    # Accept OCR/spacing variants like "C3. 3.1" or "C3 .3 .1".
    parts = re.findall(r"[A-F]|\d+", article_ref.upper())
    if len(parts) < 3:
        return article_ref in text
    section = parts[0]
    nums = parts[1:]
    pattern = rf"\b{section}\s*{nums[0]}\s*\.\s*{nums[1]}"
    if len(nums) >= 3:
        pattern += rf"\s*\.\s*{nums[2]}"
    return re.search(pattern, text, re.IGNORECASE) is not None


def _article_pattern(article_ref: str) -> re.Pattern[str]:
    parts = re.findall(r"[A-F]|\d+", article_ref.upper())
    if len(parts) < 3:
        return re.compile(re.escape(article_ref), re.IGNORECASE)
    section = parts[0]
    nums = parts[1:]
    pattern = rf"\b{section}\s*{nums[0]}\s*\.\s*{nums[1]}"
    if len(nums) >= 3:
        pattern += rf"\s*\.\s*{nums[2]}"
    return re.compile(pattern, re.IGNORECASE)


def _is_toc_like(text: str) -> bool:
    t = text or ""
    refs = re.findall(r"\b[A-F]\d+\.\d+(?:\.\d+)?\b", t)
    if len(refs) >= 8:
        return True
    if "Issue" in t and "SECTION " in t and len(refs) >= 5:
        return True
    return False


def _article_snippet(text: str, article_ref: str, radius: int = 260) -> str:
    t = re.sub(r"\s+", " ", text or "").strip()
    if not t:
        return ""
    m = _article_pattern(article_ref).search(t)
    if not m:
        return ""
    start = max(0, m.start() - radius)
    end = min(len(t), m.end() + radius)
    return t[start:end].strip()


def _normalize_snippet(text: str, article_ref: str) -> str:
    t = re.sub(r"\s+", " ", text or "").strip()
    t = t.replace("SECTION C: TECHNICAL REGULATIONS", "").strip()
    # Start near the requested article marker if present.
    m = _article_pattern(article_ref).search(t)
    if m:
        t = t[m.start():].strip()
    # Trim at next article marker to avoid mixing unrelated clauses.
    next_ref = re.search(r"\b[A-F]\d+\.\d+(?:\.\d+)?\b", t[1:])
    if next_ref:
        cut = 1 + next_ref.start()
        # Keep enough text when the first found marker is the same article.
        if cut > 120:
            t = t[:cut].strip()
    return t[:360].strip(" -;:,")


def _direct_article_matches(article_ref: str, section_hint: str | None) -> list[dict]:
    if not section_hint:
        return []
    rows = list_section_chunks(section_hint, limit=2000)
    hits = [r for r in rows if _has_article_ref((r.get("text", "") or ""), article_ref)]
    if not hits:
        return []
    non_toc = [r for r in hits if not _is_toc_like(r.get("text", ""))]
    if non_toc:
        hits = non_toc
    ref_count = re.compile(r"\b[A-F]\d+\.\d+(?:\.\d+)?\b")
    pat = _article_pattern(article_ref)
    def score(row: dict) -> tuple[float, int]:
        t = row.get("text", "") or ""
        m = pat.search(t)
        pos = m.start() if m else 10_000
        local = t[max(0, pos - 120):pos + 260]
        refs_local = max(0, len(ref_count.findall(local)) - 1)
        return (refs_local + (pos / 500.0), int(row.get("chunkIndex") or 0))
    hits.sort(
        key=score
    )
    return hits


def _rerank_matches(question: str, matches: list[dict], limit: int) -> list[dict]:
    matches = [m for m in matches if isinstance(m, dict) and not bool(m.get("isToc", False))]
    deduped: list[dict] = []
    seen = set()
    for m in matches:
        key = (m.get("source", ""), m.get("chunkIndex"))
        if key in seen:
            continue
        seen.add(key)
        deduped.append(m)
    matches = deduped
    section_hint = _extract_section_hint(question)
    if section_hint:
        section_filtered = [
            m for m in matches if f"Section {section_hint}" in (m.get("source", ""))
        ]
        if section_filtered:
            matches = section_filtered

    q_tokens = _tokens(question)
    ranked: list[tuple[float, dict]] = []
    for m in matches:
        text = m.get("text", "")
        m_tokens = _tokens(text)
        overlap = len(q_tokens.intersection(m_tokens))
        distance = _distance_of(m)
        # Lower distance is better; lexical overlap rescues relevant snippets.
        score = (overlap * 0.08) - distance
        ranked.append((score, m))
    ranked.sort(key=lambda x: x[0], reverse=True)
    selected = [m for _, m in ranked[:limit]]
    filtered = []
    for m in selected:
        distance = _distance_of(m)
        overlap = len(q_tokens.intersection(_tokens(m.get("text", ""))))
        if distance <= 0.42 or overlap >= 3:
            filtered.append(m)
    return filtered


def _context_relevance_ok(question: str, matches: list[dict]) -> bool:
    q_tokens = _tokens(question)
    stop = {
        "the", "is", "are", "a", "an", "to", "for", "of", "in", "on", "with",
        "did", "you", "see", "what", "who", "when", "where", "how", "it", "new",
    }
    anchor_tokens = [t for t in q_tokens if len(t) >= 4 and t not in stop]
    if not anchor_tokens:
        return True
    for m in matches:
        text_tokens = _tokens(m.get("text", ""))
        overlap = sum(1 for t in anchor_tokens if t in text_tokens)
        if overlap >= 2:
            return True
    return False


def _question_anchor_terms(question: str) -> list[str]:
    raw = _tokens(question)
    stop = {
        "the", "is", "are", "a", "an", "to", "for", "of", "in", "on", "with",
        "what", "who", "when", "where", "how", "does", "do", "team", "teams",
        "f1", "formula", "one", "rules", "regulation", "regulations", "article",
    }
    anchors = [t for t in raw if len(t) >= 6 and t not in stop]
    return anchors[:6]


def _anchors_present(question: str, matches: list[dict]) -> bool:
    anchors = _question_anchor_terms(question)
    if not anchors:
        return True
    blob = " ".join((m.get("text", "") or "").lower() for m in matches)
    hit = sum(1 for a in anchors if a in blob)
    return hit >= 1


def _format_rag_context(matches: list[dict]) -> str:
    lines = []
    for i, m in enumerate(matches, start=1):
        source = m.get("source", "unknown")
        section = m.get("section", "")
        add = m.get("_additional") or {}
        distance = add.get("distance", "n/a") if isinstance(add, dict) else "n/a"
        text = m.get("text", "")
        lines.append(
            f"[R{i}] source={source} section={section} distance={distance}\n{text}"
        )
    return "\n\n".join(lines)


def _compact_source(m: dict) -> dict:
    add = m.get("_additional") or {}
    return {
        "source": m.get("source", "unknown"),
        "section": m.get("section", ""),
        "chunkIndex": m.get("chunkIndex"),
        "distance": add.get("distance") if isinstance(add, dict) else None,
    }


def _preferred_domains() -> list[str]:
    return [d.strip() for d in WEB_SOURCE_DOMAINS.split(",") if d.strip()]


def _web_query_with_site_hints(question: str, domains: list[str]) -> str:
    hints = " OR ".join([f"site:{d}" for d in domains])
    if not hints:
        return question
    return f"{question} ({hints})"


def _normalize_f1_query(question: str) -> str:
    q = (question or "").strip()
    q = re.sub(r"\bredbull\b", "Red Bull", q, flags=re.IGNORECASE)
    q = re.sub(r"\bracingbulls\b", "Racing Bulls", q, flags=re.IGNORECASE)
    return q


def _extract_year(question: str) -> str:
    m = re.search(r"\b(20\d{2})\b", question or "")
    return m.group(1) if m else ""


def _query_variants(question: str, simple_fact: bool) -> list[str]:
    base = _normalize_f1_query(question)
    variants = [base]
    if simple_fact:
        variants.extend([
            f"{base} Formula 1 official source",
            f"{base} Formula 1 team page",
            f"{base} Formula 1 drivers team lineup",
        ])
        y = _extract_year(question)
        if y:
            variants.append(f"{base} {y} Formula 1 lineup")
    else:
        variants.extend([f"{base} latest", f"{base} official statement"])
    out: list[str] = []
    for v in variants:
        if v not in out:
            out.append(v)
    return out[:5]


def _merge_results(items: list[dict]) -> list[dict]:
    by_url: dict[str, dict] = {}
    for r in items:
        url = (r.get("url") or "").strip()
        if not url:
            continue
        prev = by_url.get(url)
        if not prev or float(r.get("score", 0.0)) > float(prev.get("score", 0.0)):
            by_url[url] = r
    return list(by_url.values())


def _retrieval_confidence(question: str, items: list[dict]) -> float:
    if not items:
        return 0.0
    top = items[0]
    top_score = float(top.get("score", 0.0))
    terms = [t for t in _tokens(question) if len(t) >= 5]
    blob = f"{top.get('title','')} {top.get('content','')}".lower()
    overlap = sum(1 for t in terms if t in blob)
    official_bonus = 0.08 if _is_official_url(top.get("url", "")) else 0.0
    team_tokens = _team_tokens_from_question(question)
    team_hit = 1 if (not team_tokens or any(t in _ascii_fold(blob) for t in team_tokens)) else 0
    team_bonus = 0.09 if team_hit else -0.2
    media_penalty = -0.25 if any(k in blob for k in ["gallery", "all the angles", "photo", "pictures", "video"]) else 0.0
    who_driver = (question or "").lower().startswith("who ") and "driver" in (question or "").lower()
    name_bonus = 0.12 if (who_driver and len(_extract_person_like_names(f"{top.get('title','')} {top.get('content','')}")) >= 1) else 0.0
    return min(
        1.0,
        max(
            0.0,
            (top_score * 0.72) + (min(overlap, 3) * 0.06) + official_bonus + team_bonus + media_penalty + name_bonus,
        ),
    )


def _domain_from_url(url: str) -> str:
    try:
        return (urlparse(url).netloc or "").lower()
    except Exception:
        return ""


def _is_allowed_domain(url: str, allowed_domains: list[str]) -> bool:
    host = _domain_from_url(url)
    if not host:
        return False
    normalized = [d.lower() for d in allowed_domains]
    return any(host == d or host.endswith(f".{d}") for d in normalized)


def _is_low_trust_domain(url: str) -> bool:
    host = _domain_from_url(url)
    return any(host == d or host.endswith(f".{d}") for d in LOW_TRUST_WEB_DOMAINS)


def _is_simple_fact_query(question: str) -> bool:
    q = question.lower().strip()
    starters = ("who ", "what ", "when ", "where ")
    fact_terms = ["reserve driver", "team principal", "lineup", "driver", "contract", "wins"]
    return (q.startswith(starters) or q.endswith("?")) and any(t in q for t in fact_terms)


def _is_status_query(question: str) -> bool:
    q = (question or "").lower()
    return any(t in q for t in ["penalty", "grid penalty", "ban", "suspension", "disqualified", "licence points", "license points"])


def _is_analysis_web_query(question: str) -> bool:
    q = (question or "").lower()
    markers = [
        "compare",
        "compared",
        "versus",
        "vs",
        "outlook",
        "contender",
        "midfield",
        "chances",
        "likely",
        "how do",
        "how does",
        "what are teams saying",
        "publicly",
    ]
    return any(m in q for m in markers)


def _parse_fact_block(text: str) -> tuple[str, str, str, list[str]]:
    raw = (text or "").strip()
    m_json = re.search(r"\{.*\}", raw, re.DOTALL)
    if m_json:
        try:
            obj = json.loads(m_json.group(0))
            status = str(obj.get("status", "confirmed")).lower()
            if status not in {"confirmed", "unconfirmed", "insufficient"}:
                status = "insufficient"
            answer = str(obj.get("answer", "")).strip()
            source = str(obj.get("source_url", "")).strip()
            ids = obj.get("evidence_ids", [])
            if not isinstance(ids, list):
                ids = []
            ids = [str(x).strip().upper() for x in ids if str(x).strip()]
            return status, answer, source, ids
        except Exception:
            pass
    status_m = re.search(r"(?im)^status:\s*(confirmed|unconfirmed|insufficient)\s*$", text or "")
    answer_m = re.search(r"(?im)^answer:\s*(.+)$", text or "")
    source_m = re.search(r"(?im)^source_url:\s*(https?://\S+)\s*$", text or "")
    evidence_m = re.search(r"(?im)^evidence_ids:\s*([E0-9,\s]+)\s*$", text or "")
    status = status_m.group(1).lower() if status_m else "confirmed"
    answer = answer_m.group(1).strip() if answer_m else _first_sentence(text or "")
    source = source_m.group(1).strip() if source_m else ""
    ids: list[str] = []
    if evidence_m:
        ids = [x.strip().upper() for x in evidence_m.group(1).split(",") if x.strip()]
    return status, answer, source, ids


def _evidence_text(item: dict) -> str:
    content = (item.get("content") or "").strip()
    raw = (item.get("raw_content") or "").strip()
    # Keep raw excerpt internal for model/verifier grounding, but don't expose in API output.
    raw_excerpt = re.sub(r"\s+", " ", raw)[:1200] if raw else ""
    return f"{content}\n{raw_excerpt}".strip()


def _focused_evidence_text(item: dict, question: str, max_chars: int = 900) -> str:
    content = (item.get("content") or "").strip()
    blob = re.sub(r"\s+", " ", content).strip()
    if not blob:
        return ""
    sentences = re.split(r"(?<=[.!?])\s+", blob)
    if not sentences:
        return blob[:max_chars]
    q_tokens = [t for t in _tokens(question) if len(t) >= 4]
    ranked: list[tuple[int, int, str]] = []
    for s in sentences:
        st = s.strip()
        if len(st) < 30:
            continue
        low = st.lower()
        overlap = sum(1 for t in q_tokens if t in low)
        if overlap > 0:
            ranked.append((overlap, -len(st), st))
    if ranked:
        ranked.sort(reverse=True)
        chosen = [s for _, _, s in ranked[:3]]
    else:
        chosen = [s.strip() for s in sentences[:2] if s.strip()]
    out = " ".join(chosen)
    return out[:max_chars].strip()


def _extract_named_entities(text: str) -> list[str]:
    ents = re.findall(r"\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+)+)\b", text or "")
    deny = {"Formula One", "Grand Prix", "Source"}
    out: list[str] = []
    for e in ents:
        if e in deny:
            continue
        if e not in out:
            out.append(e)
    return out


def _ascii_fold(text: str) -> str:
    norm = unicodedata.normalize("NFKD", text or "")
    return "".join(ch for ch in norm if not unicodedata.combining(ch))


def _extract_person_like_names(text: str) -> list[str]:
    folded = _ascii_fold(text or "")
    names = re.findall(r"\b([A-Z][a-z]+(?:[-'][A-Z][a-z]+)?\s+[A-Z][a-z]+(?:[-'][A-Z][a-z]+)?)\b", folded)
    deny = {
        "Formula One",
        "Grand Prix",
        "Red Bull",
        "Racing Bulls",
        "Team Chief",
        "Technical Chief",
        "Power Unit",
        "First Team",
    }
    bad_tokens = {
        "authentics", "store", "tickets", "hospitality", "experiences",
        "previous", "next", "upcoming", "privacy", "policy", "cookie",
    }
    out: list[str] = []
    for n in names:
        if n in deny:
            continue
        parts = [p.lower() for p in n.split()]
        if any(p in bad_tokens for p in parts):
            continue
        if n not in out:
            out.append(n)
    return out


def _extract_last_name_tokens(text: str) -> list[str]:
    out: list[str] = []
    for full in _extract_person_like_names(text):
        parts = full.split()
        if parts:
            last = parts[-1]
            if last not in out:
                out.append(last)
    return out


def _extract_names_from_driver_cues(sentence: str) -> list[str]:
    s = _ascii_fold(sentence or "")
    cues = [
        r"drivers?\s+([^.;:]+)",
        r"will see\s+([^.;:]+?)\s+race for",
        r"line-?up[^:]*:\s*([^.;:]+)",
    ]
    out: list[str] = []
    for pat in cues:
        for m in re.finditer(pat, s, flags=re.IGNORECASE):
            chunk = m.group(1)
            for n in _extract_person_like_names(chunk):
                if n not in out:
                    out.append(n)
    return out


def _is_exec_mention(sentence: str, name: str) -> bool:
    s = _ascii_fold(sentence or "")
    n = _ascii_fold(name or "")
    i = s.find(n)
    if i < 0:
        return False
    pre = s[max(0, i - 40):i].lower()
    titles = [
        "ceo",
        "chief",
        "head of",
        "team principal",
        "principal",
        "president",
        "director",
    ]
    return any(t in pre for t in titles)


def _name_candidates_from_items(items: list[dict], question: str, limit: int = 12) -> list[str]:
    names: list[str] = []
    for r in items[:5]:
        blob = f"{r.get('title','')} {_focused_evidence_text(r, question, max_chars=700)}"
        for n in _extract_person_like_names(blob):
            if n not in names:
                names.append(n)
            if len(names) >= limit:
                return names
    return names


def _team_tokens_from_question(question: str) -> list[str]:
    q = _ascii_fold((question or "").lower())
    teams = [
        "mclaren", "ferrari", "mercedes", "red bull", "redbull", "racing bulls",
        "williams", "aston martin", "audi", "haas", "alpine", "cadillac", "sauber",
    ]
    hits: list[str] = []
    for t in teams:
        if t in q:
            norm = t.replace("redbull", "red bull")
            if norm not in hits:
                hits.append(norm)
    return hits


def _question_role(question: str) -> str:
    q = (question or "").lower()
    if "reserve" in q:
        return "reserve"
    if "driver" in q:
        return "driver"
    return "unknown"


def _extract_names_for_question(items: list[dict], question: str) -> list[str]:
    teams = _team_tokens_from_question(question)
    role = _question_role(question)
    target_count = 2 if re.search(r"\bdrivers\b", (question or "").lower()) else 1
    score_by_name: dict[str, float] = {}
    seen_ctx: dict[str, str] = {}
    for r in items[:6]:
        url = r.get("url", "")
        official_bonus = 0.8 if _is_official_url(url) else 0.0
        text = _ascii_fold(f"{r.get('title','')} {_focused_evidence_text(r, question, max_chars=1000)}")
        title_low = _ascii_fold((r.get("title", "") or "").lower())
        title_has_team = (not teams) or any(t in title_low for t in teams)
        low = text.lower()
        sentences = re.split(r"(?<=[.!?])\s+", text)
        for s in sentences:
            sl = s.lower()
            sentence_has_team = any(t in sl for t in teams) if teams else True
            if teams and not sentence_has_team and not title_has_team:
                continue
            if role == "reserve" and "reserve" not in sl:
                continue
            if role == "driver" and not any(k in sl for k in [" driver", "drivers", " race for ", "line-up", "lineup"]):
                continue
            if role == "driver":
                cue_names = _extract_names_from_driver_cues(s)
                for name in cue_names:
                    sc = 2.0 + official_bonus
                    if _is_exec_mention(s, name):
                        sc -= 1.0
                    score_by_name[name] = score_by_name.get(name, 0.0) + sc
                    seen_ctx[name] = s
            for name in _extract_person_like_names(s):
                if "Formula" in name:
                    continue
                sc = 1.0 + official_bonus
                if role == "driver" and "reserve" in sl:
                    sc -= 0.9
                if role == "driver" and _is_exec_mention(s, name):
                    sc -= 1.0
                score_by_name[name] = score_by_name.get(name, 0.0) + sc
                seen_ctx[name] = s
    ranked = sorted(score_by_name.items(), key=lambda kv: kv[1], reverse=True)
    names = [n for n, s in ranked if s > 0.7]
    if target_count > 1 and len(names) >= target_count:
        return names[:target_count]
    return names[:max(1, target_count)]


def _verify_entities_in_evidence(answer: str, evidence_text: str) -> tuple[bool, list[str]]:
    ans_entities = _extract_named_entities(answer)
    if not ans_entities:
        return True, []
    ev = _ascii_fold(evidence_text or "").lower()
    missing = [e for e in ans_entities if _ascii_fold(e).lower() not in ev]
    return len(missing) == 0, missing


def _is_weak_web_evidence(items: list[dict]) -> bool:
    if not items:
        return True
    snippets = " ".join((r.get("content", "") or "") for r in items[:3]).lower()
    low_signal_markers = ["subscribe", "ad-blocker", "enable javascript", "cookie", "sign in"]
    avg_len = sum(len((r.get("content", "") or "")) for r in items[:3]) / max(1, min(3, len(items)))
    has_low_signal = any(m in snippets for m in low_signal_markers)
    has_official = any(_is_official_url(r.get("url", "")) for r in items[:3])
    if avg_len < 90 and has_low_signal and not has_official:
        return True
    return False


def _domain_priority(url: str) -> int:
    host = _domain_from_url(url)
    for i, d in enumerate(OFFICIAL_PRIORITY_DOMAINS):
        if host == d or host.endswith(f".{d}"):
            return i
    return len(OFFICIAL_PRIORITY_DOMAINS) + 1


def _sort_web_items(items: list[dict]) -> list[dict]:
    return sorted(
        items,
        key=lambda r: (
            _domain_priority(r.get("url", "")),
            -float(r.get("score", 0.0)),
        ),
    )


def _sort_fact_items(question: str, items: list[dict]) -> list[dict]:
    q = (question or "").lower()
    q_tokens = [t for t in _tokens(q) if len(t) >= 4]
    asks_race_drivers = ("drivers" in q or "driver lineup" in q) and "reserve" not in q
    team_tokens = _team_tokens_from_question(question)

    def rank(r: dict) -> tuple[float, float]:
        title = (r.get("title", "") or "").lower()
        content = (r.get("content", "") or "").lower()
        blob = f"{title} {content}"
        base = float(r.get("score", 0.0))
        title_overlap = sum(1 for t in q_tokens if t in title)
        content_overlap = sum(1 for t in q_tokens if t in content)
        official_bonus = 0.24 if _is_official_url(r.get("url", "")) else 0.0
        penalty = 0.0
        if any(k in blob for k in ["gallery", "all the angles", "photo", "pictures", "video", "highlights"]):
            penalty += 0.25
        if team_tokens and not any(t in _ascii_fold(blob) for t in team_tokens):
            penalty += 0.22
        if asks_race_drivers and any(k in f"{title} {content}" for k in ["reserve", "academy", "junior", "f2", "f3"]):
            penalty += 0.18
        quality = (title_overlap * 0.11) + (content_overlap * 0.05) + official_bonus - penalty
        return quality, base

    return sorted(items, key=rank, reverse=True)


def _clean_result_item(item: dict, preview: bool = False) -> dict:
    cleaned = dict(item)
    cleaned.pop("raw_content", None)
    if preview and isinstance(cleaned.get("content"), str):
        cleaned["content"] = cleaned["content"][:280]
    return cleaned


def _is_official_url(url: str) -> bool:
    host = _domain_from_url(url)
    return any(host == d or host.endswith(f".{d}") for d in OFFICIAL_PRIORITY_DOMAINS)


def _is_high_trust_url(url: str) -> bool:
    host = _domain_from_url(url)
    return any(host == d or host.endswith(f".{d}") for d in HIGH_TRUST_WEB_DOMAINS)


def _pick_best_source_url(items: list[dict], question: str) -> str:
    if not items:
        return ""
    q_tokens = [t for t in _tokens(question) if len(t) >= 4]
    def score(r: dict) -> float:
        title = (r.get("title", "") or "").lower()
        content = (r.get("content", "") or "").lower()
        blob = f"{title} {content}"
        overlap = sum(1 for t in q_tokens if t in blob)
        media_pen = 0.35 if any(k in blob for k in ["gallery", "photo", "video", "pictures", "highlights"]) else 0.0
        official = 0.25 if _is_official_url(r.get("url", "")) else 0.0
        return overlap * 0.12 + official - media_pen + float(r.get("score", 0.0)) * 0.05
    ranked = sorted(items, key=score, reverse=True)
    return ranked[0].get("url", "") or ""


def _has_official_evidence(items: list[dict]) -> bool:
    return any(_is_official_url(r.get("url", "")) for r in items)


def _rule_references_from_matches(matches: list[dict]) -> list[str]:
    refs: list[str] = []
    article_re = re.compile(r"\b([A-F]\d+\.\d+(?:\.\d+)?)\b")
    for m in matches:
        section = m.get("section", "")
        source = m.get("source", "")
        text = m.get("text", "")
        if section:
            refs.append(f"Section {section}")
        else:
            sec_match = re.search(r"Section\s+([A-F])", source)
            if sec_match:
                refs.append(f"Section {sec_match.group(1)}")
        for a in article_re.findall(text):
            refs.append(f"Article {a}")
    dedup: list[str] = []
    seen = set()
    for r in refs:
        if r not in seen:
            dedup.append(r)
            seen.add(r)
    return dedup[:6]


def _first_sentence(text: str) -> str:
    parts = re.split(r"(?<=[.!?])\s+", (text or "").strip())
    return parts[0].strip() if parts and parts[0].strip() else (text or "").strip()


def _clean_answer_preface(text: str) -> str:
    t = (text or "").strip()
    t = re.sub(r"(?i)^here'?s the answer:\s*", "", t).strip()
    t = re.sub(r"(?i)^quick take:\s*", "", t).strip()
    t = re.sub(r"(?i)^verdict:\s*", "", t).strip()
    return t


def _is_legality_question(question: str) -> bool:
    q = question.lower()
    return any(k in q for k in ["is it legal", "legal", "legality", "illegal", "allowed"])


def _combined_policy_answer(rag: dict, web: dict, question: str) -> str:
    rag_answer_text = _clean_answer_preface(rag.get("answer", RAG_NO_EVIDENCE_MSG))
    web_results = web.get("results", [])
    is_legal_q = _is_legality_question(question)
    ql = question.lower()
    detailed = any(k in ql for k in ["compare", "how do", "analysis", "impact", "outlook", "why"])
    asks_public_reaction = any(k in ql for k in ["teams are saying", "publicly", "reaction", "paddock"])
    if rag_answer_text == RAG_SCOPE_GUARD_MSG:
        if web_results:
            web_summary = _first_sentence(web.get("answer", "")) or "I found web context, but not an indexed rulebook for that year."
            return (
                "I only have FIA 2026 regulations in the indexed PDFs. "
                f"For this non-2026 rule question, web context says: {web_summary}"
            )
        return (
            "I only have FIA 2026 regulations in the indexed PDFs, and I couldn't find strong web evidence for that non-2026 rule query."
        )

    refs = _rule_references_from_matches(rag.get("sources", []))
    refs_line = "; ".join(refs) if refs else "no confident article references extracted"
    web_summary = _clean_answer_preface(_first_sentence(web.get("answer", ""))) if web_results else "No strong web evidence found."
    web_urls = ", ".join([r.get("url", "") for r in web_results[:2] if r.get("url")])

    if detailed and asks_public_reaction:
        blob = " ".join(
            f"{r.get('title','')} {r.get('content','')}".lower() for r in web_results[:3]
        )
        neg = any(k in blob for k in ["criticise", "criticize", "concern", "complicated", "dispute", "debate"])
        pos = any(k in blob for k in ["support", "welcomed", "attractive", "positive", "committed"])
        if neg and pos:
            public_line = "Public reactions look mixed: some see the package as attractive for manufacturers, while others raise complexity/performance concerns."
        elif neg:
            public_line = "Public reactions currently lean cautious, with concerns about complexity and on-track impact."
        elif pos:
            public_line = "Public reactions are mostly supportive so far, especially around manufacturer interest and sustainability goals."
        else:
            public_line = web_summary if web_summary else "Public team reaction evidence is still limited in the retrieved sources."
        bottom = "Rule direction and public messaging are broadly aligned, but detailed competitive claims remain early."
        if not web_results:
            public_line = "I couldn't find reliable public reaction evidence yet."
            bottom = "I can compare in more detail once better team-comment sources are available."
        detail_prompt = (
            "Write the answer in EXACTLY these 4 sections with these sentence counts:\n"
            "Rulebook summary: 3 to 4 sentences.\n"
            "Public/team reaction: 2 sentences.\n"
            "Agreement vs tension: 2 sentences.\n"
            "Bottom line: 1 sentence.\n"
            "Use plain text section labels exactly as above.\n"
            "No bullets.\n"
            "Do not invent new facts.\n\n"
            f"Question: {question}\n"
            f"Rulebook: {rag_answer_text}\n"
            f"Public signal summary: {public_line}\n"
            f"Bottom-line guidance: {bottom}\n"
            f"Web source hints: {web_urls if web_urls else 'none'}"
        )
        return generate(
            detail_prompt,
            system=f"{TOOL_DESCRIPTIONS_TEXT}\nReturn grounded synthesis only.",
            temperature=0.0,
        ).strip()

    # Avoid speculative legal verdicts when no official decision evidence exists.
    if is_legal_q and (not web_results or not _has_official_evidence(web_results)):
        return "Legality is unconfirmed from available evidence. I need an FIA/F1 official source or steward document to confirm."

    prompt = (
        "You are an F1 assistant combining rulebook and web signals.\n"
        "Use only the provided inputs. Do not invent facts.\n"
        "If web evidence is weak, say that clearly.\n"
        "Answer style:\n"
        f"- {'6 to 8 sentences' if detailed else '2 to 3 sentences'}\n"
        "- Natural, direct.\n"
        "- For detailed answers include: what the rules require, what teams/public signals suggest, where they align/diverge, and one practical takeaway.\n"
        "- Do not use bullet points.\n"
        "- Mention article refs only if confident.\n\n"
        f"Question: {question}\n"
        f"Rulebook answer: {rag_answer_text}\n"
        f"Rule references: {refs_line}\n"
        f"Web summary: {web_summary}\n"
        f"Web sources: {web_urls if web_urls else 'none'}"
    )
    return generate(
        prompt,
        system=f"{TOOL_DESCRIPTIONS_TEXT}\nReturn concise grounded synthesis only.",
        temperature=0.0,
    ).strip()


def rag_answer(question: str, top_k: int = 6) -> dict:
    if _is_regulation_query(question) and _has_non_2026_regulation_year(question):
        return {
            "answer": RAG_SCOPE_GUARD_MSG,
            "sources": [],
            "sources_preview": [],
        }

    article_match = re.search(r"\b([A-F]\d+\.\d+(?:\.\d+)?)\b", question, re.IGNORECASE)
    article_ref = article_match.group(1).upper() if article_match else ""
    vector = embed_text(question)
    section_hint = _extract_section_hint(question)
    candidates = search_similar(vector, limit=max(18, top_k * 3), section_hint=section_hint)
    lexical_boost = _lexical_candidates(question, section_hint=section_hint, limit=max(12, top_k * 2))
    if lexical_boost:
        candidates = lexical_boost + candidates
    if article_ref:
        sec = article_ref[0]
        lexical = [
            m for m in list_section_chunks(sec, limit=2000)
            if _has_article_ref((m.get("text", "") or ""), article_ref)
        ]
        if lexical:
            candidates = lexical
    matches = _rerank_matches(question, candidates, top_k)
    if not matches:
        return {"answer": RAG_NO_EVIDENCE_MSG, "sources": []}
    if article_ref and not any(_has_article_ref((m.get("text", "") or ""), article_ref) for m in matches):
        return {"answer": RAG_NO_EVIDENCE_MSG, "sources": []}
    if (not article_ref) and (not _context_relevance_ok(question, matches)):
        return {"answer": RAG_NO_EVIDENCE_MSG, "sources": []}
    if (not article_ref) and (not _anchors_present(question, matches)):
        return {"answer": RAG_NO_EVIDENCE_MSG, "sources": []}
    context = _format_rag_context(matches)
    prompt = (
        "You are an F1 regulations assistant.\n"
        "Rules:\n"
        "1) Use only the RAG context.\n"
        "2) If evidence is missing or conflicting, say: I couldn't find a clear answer in the indexed FIA 2026 PDFs for that phrasing.\n"
        "3) Cite supporting snippets using [R1], [R2], etc.\n"
        "4) Keep answer concise and factual.\n"
        "5) Do not copy raw metadata lines (source=, section=, distance=) into the answer.\n\n"
        "Output format:\n"
        "- One direct answer sentence.\n"
        "- 1 short bullet point.\n"
        "- Final line: Citations: [R#], [R#]\n"
        "- Keep it brief and only answer what was asked.\n\n"
        f"Question: {question}\n\nContext:\n{context}"
    )
    answer = generate(
        prompt,
        system=f"{TOOL_DESCRIPTIONS_TEXT}\nReturn only grounded regulatory facts and cite snippet IDs.",
        temperature=0.0,
    )
    return {
        "answer": answer,
        "sources": matches,
        "sources_preview": [_compact_source(m) for m in matches[:3]],
    }


def web_answer(
    question: str,
    max_results: int = 5,
    strict_domains: bool = False,
    include_fan_context: bool = False,
) -> dict:
    if not TAVILY_API_KEY:
        raise RuntimeError("TAVILY_API_KEY is not set")
    client = TavilyClient(api_key=TAVILY_API_KEY)
    preferred_domains = _preferred_domains()
    simple_fact = _is_simple_fact_query(question)
    use_raw = False
    variants = _query_variants(question, simple_fact=simple_fact)

    def _search_once(q: str) -> list[dict]:
        kwargs = {
            "query": _web_query_with_site_hints(q, preferred_domains) if strict_domains else q,
            "search_depth": "basic",
            "max_results": max_results,
            "include_answer": False,
            "include_raw_content": use_raw,
        }
        if strict_domains:
            kwargs["include_domains"] = preferred_domains
        payload = client.search(**kwargs)
        return payload.get("results", []) or []

    queries_used: list[str] = []
    merged_raw: list[dict] = []
    fan_context: list[dict] = []
    items: list[dict] = []

    # Staged retrieval: one query first, then expand only if confidence is low.
    for i, q in enumerate(variants[:3]):
        queries_used.append(q)
        batch = _search_once(q)
        merged_raw = _merge_results(merged_raw + batch)
        fan_context = _merge_results(fan_context + [r for r in merged_raw if _is_low_trust_domain(r.get("url", ""))])
        filtered = [r for r in merged_raw if not _is_low_trust_domain(r.get("url", ""))]
        if strict_domains:
            filtered = [r for r in filtered if _is_allowed_domain(r.get("url", ""), preferred_domains)]
        items = _sort_fact_items(question, filtered) if simple_fact else _sort_web_items(filtered)
        conf = _retrieval_confidence(question, items)
        if i == 0 and conf >= 0.76:
            break
        if i >= 1 and conf >= 0.66:
            break

    # Broad fallback only when non-strict and still low signal.
    if (not items or _retrieval_confidence(question, items) < 0.52) and not strict_domains:
        fb_query = f"{_normalize_f1_query(question)} Formula 1"
        queries_used.append(fb_query)
        fb_batch = _search_once(fb_query)
        merged_raw = _merge_results(merged_raw + fb_batch)
        fan_context = _merge_results(fan_context + [r for r in merged_raw if _is_low_trust_domain(r.get("url", ""))])
        fb_filtered = [r for r in merged_raw if not _is_low_trust_domain(r.get("url", ""))]
        items = _sort_fact_items(question, fb_filtered) if simple_fact else _sort_web_items(fb_filtered)

    clean_items = [_clean_result_item(r, preview=False) for r in items]
    preview_items = [_clean_result_item(r, preview=True) for r in items]

    if not items:
        msg = (
            "I could not find results from allowed domains only."
            if strict_domains
            else "I could not find reliable web results for this question right now."
        )
        return {
            "answer": msg,
            "results": [],
            "sources_preview": [],
            "search_meta": {
                "preferred_domains": preferred_domains,
                "query_used": queries_used[0] if queries_used else question,
                "queries_used": queries_used,
                "strict_domains": strict_domains,
            },
        }

    # For penalties/sanctions status queries, require high-trust evidence.
    if _is_status_query(question):
        trusted_items = [r for r in items if _is_high_trust_url(r.get("url", ""))]
        if trusted_items:
            items = _sort_fact_items(question, trusted_items) if simple_fact else _sort_web_items(trusted_items)
            clean_items = [_clean_result_item(r, preview=False) for r in items]
            preview_items = [_clean_result_item(r, preview=True) for r in items]
        else:
            return {
                "answer": "I couldn't verify that from reliable motorsport sources yet.",
                "results": clean_items,
                "sources_preview": preview_items[:3],
                "fan_context_preview": [],
                "search_meta": {
                    "preferred_domains": preferred_domains,
                    "query_used": queries_used[0] if queries_used else question,
                    "queries_used": queries_used,
                    "strict_domains": strict_domains,
                },
            }

    if _is_weak_web_evidence(clean_items) and not simple_fact:
        return {
            "answer": "I found very weak web signal for this one. Try rephrasing with team/year for a cleaner answer.",
            "results": clean_items,
            "sources_preview": preview_items[:3],
            "fan_context_preview": [],
            "search_meta": {
                "preferred_domains": preferred_domains,
                "query_used": queries_used[0] if queries_used else question,
                "queries_used": queries_used,
                "strict_domains": strict_domains,
            },
        }
    context = "\n\n".join(
        [
            f"Result {i+1}: {r['title']}\n{_focused_evidence_text(r, question)}\nURL: {r['url']}"
            for i, r in enumerate(items[:5])
        ]
    )
    if simple_fact:
        qna_answer = ""
        try:
            qna_answer = client.qna_search(
                query=question,
                search_depth="advanced",
                topic="general",
                max_results=max_results,
                include_domains=preferred_domains if strict_domains else None,
            )
        except Exception:
            qna_answer = ""

        if qna_answer:
            best_src = _pick_best_source_url(items[:5], question)
            final = _first_sentence(qna_answer).strip()
            if best_src:
                final = f"{final}\nSource: {best_src}"
            return {
                "answer": final,
                "results": clean_items,
                "sources_preview": preview_items[:3],
                "fan_context_preview": (
                    [
                        {"url": r.get("url", ""), "title": r.get("title", "")}
                        for r in fan_context[:2]
                    ]
                    if include_fan_context and not strict_domains
                    else []
                ),
                "search_meta": {
                    "preferred_domains": preferred_domains,
                    "query_used": queries_used[0] if queries_used else question,
                    "queries_used": queries_used,
                    "strict_domains": strict_domains,
                },
            }

    if (not simple_fact) and _is_analysis_web_query(question):
        qna_answer = ""
        try:
            analysis_domains = preferred_domains if strict_domains else list(HIGH_TRUST_WEB_DOMAINS)
            qna_answer = client.qna_search(
                query=question,
                search_depth="advanced",
                topic="general",
                max_results=max_results,
                include_domains=analysis_domains,
            )
        except Exception:
            qna_answer = ""
        if qna_answer:
            best_src = _pick_best_source_url(items[:5], question)
            final = qna_answer.strip()
            if best_src:
                final = f"{final}\nSource: {best_src}"
            return {
                "answer": final,
                "results": clean_items,
                "sources_preview": preview_items[:3],
                "fan_context_preview": (
                    [
                        {"url": r.get("url", ""), "title": r.get("title", "")}
                        for r in fan_context[:2]
                    ]
                    if include_fan_context and not strict_domains
                    else []
                ),
                "search_meta": {
                    "preferred_domains": preferred_domains,
                    "query_used": queries_used[0] if queries_used else question,
                    "queries_used": queries_used,
                    "strict_domains": strict_domains,
                },
            }

        evidence_items = items[:5]
        evidence = "\n".join(
            [
                f"[E{i+1}] domain={_domain_from_url(r.get('url',''))} url={r.get('url','')}\n"
                f"title={r.get('title','')}\n"
                f"snippet={_focused_evidence_text(r, question)}"
                for i, r in enumerate(evidence_items)
            ]
        )
        prompt = (
            "You are an F1 facts assistant. Use only provided evidence.\n"
            "Return JSON only with keys: status, answer, source_url, evidence_ids.\n"
            "Allowed status: confirmed, unconfirmed, insufficient.\n"
            "evidence_ids must be a JSON array of E# strings.\n"
            "Rules:\n"
            "- Prefer official sources when available.\n"
            "- Do not infer or guess missing facts.\n"
            "- If evidence is conflicting/ambiguous, use insufficient.\n"
            "- Keep answer to one short sentence.\n\n"
            f"Question: {question}\n\nEvidence:\n{evidence}"
        )
    else:
        prompt = (
            "You are an F1 news assistant. Summarize ONLY what is supported by the provided results. "
            "If results are weak/incomplete, say that explicitly.\n\n"
            "Tone: natural and factual.\n"
            "Output format:\n"
            "- If question asks comparison/explanation: 4 to 6 short sentences.\n"
            "- Otherwise: 2 to 3 short sentences.\n"
            "- Final line: Sources: URL1, URL2\n"
            "- Keep it concise and answer only what is asked.\n\n"
            "Hard rules:\n"
            "- No claims not present in results.\n"
            "- No generic hype language.\n"
            "- Prefer official-domain evidence when present.\n\n"
            f"Question: {question}\n\nResults:\n{context}"
        )
    answer = generate(
        prompt,
        system=f"{TOOL_DESCRIPTIONS_TEXT}\nBe concise and include URLs when relevant.",
        temperature=0.0,
    )
    if simple_fact and clean_items:
        top_url = clean_items[0].get("url", "")
        if not _is_official_url(top_url):
            official = next((r.get("url", "") for r in clean_items if _is_official_url(r.get("url", ""))), "")
            if official:
                top_url = official
        evidence_map = {f"E{i+1}": r for i, r in enumerate(items[:5])}
        status, parsed_answer, parsed_source, evidence_ids = _parse_fact_block(answer)
        evidence_ids = [eid for eid in evidence_ids if eid in evidence_map]
        if not evidence_ids:
            evidence_ids = list(evidence_map.keys())[:2]
        cited_text = " ".join(
            f"{evidence_map[eid].get('title','')} {_evidence_text(evidence_map[eid])}"
            for eid in evidence_ids
        )
        ok, _missing = _verify_entities_in_evidence(parsed_answer, cited_text)
        if not ok:
            status = "insufficient"
            parsed_answer = "I couldn't verify that claim from the cited sources."
        if status in {"unconfirmed", "insufficient"} and len(parsed_answer.strip()) < 12:
            parsed_answer = "I couldn't confirm that from reliable sources yet."
        valid_urls = {r.get("url", "") for r in clean_items}
        src = parsed_source if parsed_source in valid_urls else ""
        if not src:
            src = evidence_map[evidence_ids[0]].get("url", "") if evidence_ids else top_url
        answer = parsed_answer.strip()
        if src:
            answer = f"{answer}\nSource: {src}"

    # Small legal-safety guard inspired by production practice:
    # do not emit confident legal claims without official-source evidence.
    if _is_legality_question(question) and not _has_official_evidence(clean_items):
        top = clean_items[0].get("url", "") if clean_items else ""
        answer = (
            "Legality is unconfirmed from available evidence.\n"
            "I need an official FIA/F1 source or steward document to confirm.\n"
            f"Source: {top}" if top else "Legality is unconfirmed from available evidence."
        )
    return {
        "answer": answer,
        "results": clean_items,
        "sources_preview": preview_items[:3],
        "fan_context_preview": (
            [
                {"url": r.get("url", ""), "title": r.get("title", "")}
                for r in fan_context[:2]
            ]
            if include_fan_context and not strict_domains
            else []
        ),
        "search_meta": {
            "preferred_domains": preferred_domains,
            "query_used": queries_used[0] if queries_used else question,
            "queries_used": queries_used,
            "strict_domains": strict_domains,
        },
    }


def combined_answer(
    question: str,
    mode: str = "combined",
    strict_domains: bool = False,
    include_fan_context: bool = False,
) -> dict:
    mode = mode.lower()
    if mode == "rag":
        rag = rag_answer(question, top_k=6)
        return {
            "answer": rag.get("answer"),
            "rag": rag,
            "web": {"skipped": True},
            "sources_preview": {"rag": rag.get("sources_preview", []), "web": []},
            "mode_used": "rag",
        }
    if mode == "web":
        web = web_answer(
            question,
            max_results=5,
            strict_domains=strict_domains,
            include_fan_context=include_fan_context,
        )
        return {
            "answer": web.get("answer"),
            "rag": {"skipped": True},
            "web": web,
            "sources_preview": {"rag": [], "web": web.get("sources_preview", [])},
            "fan_context_preview": web.get("fan_context_preview", []),
            "mode_used": "web",
        }

    rag = rag_answer(question, top_k=6)
    ql = question.lower()
    asks_public_reaction = any(k in ql for k in ["teams are saying", "publicly", "reaction", "what teams say", "paddock"])
    # For regulation+web synthesis, prefer official-domain web evidence by default,
    # except reaction/public-opinion style questions where broader web is needed.
    prefer_official_web = _is_regulation_query(question) and (not asks_public_reaction)
    try:
        web = web_answer(
            question,
            max_results=5,
            strict_domains=(strict_domains or prefer_official_web),
            include_fan_context=include_fan_context,
        )
        # If official-only pass is empty and caller did not force strict, retry broader web.
        if (
            prefer_official_web
            and (not strict_domains)
            and isinstance(web, dict)
            and not web.get("results")
        ):
            web = web_answer(
                question,
                max_results=5,
                strict_domains=False,
                include_fan_context=include_fan_context,
            )
    except Exception as exc:
        web = {"error": str(exc), "results": []}

    web_results = web.get("results", [])
    # If the question is not regulation/rule-oriented, combined mode should behave
    # like web mode to avoid noisy policy-template responses.
    if not _is_regulation_query(question):
        return {
            "answer": web.get("answer", "I could not find reliable web results for this question right now."),
            "rag": rag,
            "web": web,
            "sources_preview": {
                "rag": rag.get("sources_preview", []),
                "web": web.get("sources_preview", []),
            },
            "fan_context_preview": web.get("fan_context_preview", []),
            "mode_used": "combined",
        }

    rag_ctx = _format_rag_context(rag.get("sources", []))
    web_ctx = "\n\n".join(
        [f"Web {i+1}: {r['title']}\n{r['content']}\nURL: {r['url']}" for i, r in enumerate(web_results)]
    )
    if not web_results:
        web_notice = web.get("answer") or web.get("error") or "No web evidence available."
        web_ctx = f"NO_WEB_EVIDENCE: {web_notice}"
        if strict_domains:
            quick_answer = _combined_policy_answer(rag, web, question)
            return {
                "answer": quick_answer,
                "rag": rag,
                "web": web,
                "sources_preview": {
                    "rag": rag.get("sources_preview", []),
                    "web": [],
                },
                "fan_context_preview": web.get("fan_context_preview", []),
                "mode_used": "combined",
            }

    answer = _combined_policy_answer(rag, web, question)

    return {
        "answer": answer,
        "rag": rag,
        "web": web,
        "sources_preview": {
            "rag": rag.get("sources_preview", []),
            "web": web.get("sources_preview", []),
        },
        "fan_context_preview": web.get("fan_context_preview", []),
        "mode_used": "combined",
    }


# CrewAI hook (we'll wire this later)
# def crewai_answer(question: str) -> dict:
#     ...
