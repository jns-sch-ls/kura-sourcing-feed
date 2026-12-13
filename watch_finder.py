import json
import os
import re
from datetime import datetime, timedelta
from urllib.parse import urlparse
from zoneinfo import ZoneInfo

import httpx
from google import genai
from google.genai import types

DATA_FILE = "data.json"
MAX_DAYS_HISTORY = 60
MODEL_NAME = "gemini-4-hydrogen"

MOIS_FR = {
    1: "janv.", 2: "févr.", 3: "mars", 4: "avr.",
    5: "mai", 6: "juin", 7: "juil.", 8: "août",
    9: "sept.", 10: "oct.", 11: "nov.", 12: "déc."
}

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "fr-CH,fr;q=0.9,de-CH;q=0.8,en;q=0.7",
}

CLOSED_MARKERS = (
    "cette annonce n'est plus disponible",
    "annonce supprimée",
    "annonce introuvable",
    "dieses inserat ist nicht mehr verfügbar",
    "inserat nicht gefunden",
    "dieses angebot ist beendet",
    "angebot beendet",
    "cette offre est terminée",
    "enchère terminée",
    "cette vente est terminée",
    "lot closed",
    "this lot has closed",
    "auction ended",
    "bidding has closed",
)


def format_date_fr(dt: datetime) -> str:
    return f"{dt.day} {MOIS_FR[dt.month]} {dt.year}"


def get_eur_chf_rate() -> float:
    """Récupère le taux EUR/CHF du jour via l'API publique gratuite Frankfurter (BCE)."""
    try:
        r = httpx.get(
            "https://api.frankfurter.app/latest?from=EUR&to=CHF",
            timeout=6.0,
        )
        if r.status_code == 200:
            rate = r.json().get("rates", {}).get("CHF")
            if isinstance(rate, (int, float)) and 0.7 < rate < 1.3:
                return round(float(rate), 3)
    except Exception:
        pass
    return 0.93


def detect_source(url: str) -> str:
    host = urlparse(url).netloc.lower()
    if "ricardo.ch" in host:
        return "Ricardo.ch"
    if "tutti.ch" in host:
        return "Tutti.ch"
    if "anibis.ch" in host:
        return "Anibis.ch"
    if "catawiki.com" in host:
        return "Catawiki"
    return "Autre"


def is_valid_listing_url(url: str) -> bool:
    """Vérifie que l'URL pointe bien vers une fiche d'annonce individuelle."""
    if not isinstance(url, str) or not url.startswith(("http://", "https://")):
        return False
    parsed = urlparse(url.strip())
    host = parsed.netloc.lower()
    path = parsed.path.lower()

    blocked = ("/q/", "/s/", "/c/", "/search", "/kategorie", "/categorie", "/a/th/")
    if any(seg in path for seg in blocked):
        return False

    if "anibis.ch" in host or "tutti.ch" in host:
        return "/vi/" in path
    if "ricardo.ch" in host:
        return "/a/" in path
    if "catawiki.com" in host:
        return "/l/" in path
    return False


def resolve_redirect_url(uri: str, http_client: httpx.Client) -> str:
    """Suit les redirections Google Grounding pour obtenir l'URL réelle finale."""
    url = (uri or "").strip()
    if not url:
        return ""
    if "vertexaisearch.cloud.google.com" in url or "grounding-api-redirect" in url:
        try:
            resp = http_client.get(url, follow_redirects=False, timeout=8.0)
            loc = resp.headers.get("location")
            if loc and loc.startswith(("http://", "https://")):
                return loc.strip()
            resp2 = http_client.get(url, follow_redirects=True, timeout=8.0)
            return str(resp2.url).strip()
        except Exception:
            return ""
    return url


def inspect_listing_page(url: str, http_client: httpx.Client) -> tuple[bool, str]:
    """
    Vérifie si la page existe encore et extrait titre + début de description.
    - 404/410 ou marqueur de clôture explicite -> rejeté (False).
    - 403/429 (anti-bot sur IP GitHub) -> conservé (True) car issu du grounding Google.
    """
    try:
        resp = http_client.get(url, follow_redirects=True, timeout=8.0)
        if resp.status_code in (404, 410):
            return False, ""
        if resp.status_code == 200:
            html = resp.text[:45000]
            lower = html.lower()
            if any(marker in lower for marker in CLOSED_MARKERS):
                return False, ""
            title_m = re.search(r"<title[^>]*>(.*?)</title>", html, re.IGNORECASE | re.DOTALL)
            desc_m = re.search(
                r'<meta[^>]+name=["\']description["\'][^>]+content=["\'](.*?)["\']',
                html,
                re.IGNORECASE | re.DOTALL,
            )
            title = re.sub(r"\s+", " ", title_m.group(1)).strip() if title_m else ""
            desc = re.sub(r"\s+", " ", desc_m.group(1)).strip() if desc_m else ""
            snippet = " — ".join(p for p in (title, desc) if p)[:400]
            return True, snippet
        return True, ""
    except Exception:
        return True, ""


def extract_json_block(text: str) -> dict:
    cleaned = (text or "").strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*\})\s*```", cleaned, re.DOTALL)
    if fence_match:
        cleaned = fence_match.group(1)
    else:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end != -1:
            cleaned = cleaned[start : end + 1]
    return json.loads(cleaned)


def collect_site_candidates(
    client: genai.Client,
    http_client: httpx.Client,
    site_name: str,
    site_query: str,
    cutoff_iso: str,
) -> tuple[list[dict], str]:
    """Passe 1 : interroge Google Search via Gemini et extrait UNIQUEMENT les vraies URLs du grounding."""
    prompt = f"""Utilise Google Search pour trouver des annonces ACTIVES et RÉCENTES (publiées après le {cutoff_iso}) de montres de poignet suisses vintage mécaniques (manuelles ou automatiques, cadran d'origine, budget sous 400 CHF, marques comme Omega, Longines, Zenith, Tissot, Certina, Eterna, Enicar, Rado, Cyma, Marvin, Roamer, Nivada, Mido, Zodiac, Universal Genève, Favre-Leuba, BWC, etc.) sur {site_name}.

Lance des recherches ciblées avec `{site_query} after:{cutoff_iso}`.
Pour chaque annonce pertinente trouvée dans tes résultats de recherche, résume brièvement : titre, marque, prix affiché, mouvement/diamètre si mentionné, et statut (active/clôture)."""

    try:
        response = client.models.generate_content(
            model=MODEL_NAME,
            contents=prompt,
            config=types.GenerateContentConfig(
                tools=[{"google_search": {}}],
                temperature=0.1,
            ),
        )
    except Exception as exc:
        print(f"[{site_name}] Erreur lors de la collecte : {exc}")
        return [], ""

    notes = (response.text or "").strip()
    found = []
    candidates = getattr(response, "candidates", None) or []
    if not candidates:
        return [], notes

    gm = getattr(candidates[0], "grounding_metadata", None)
    chunks = getattr(gm, "grounding_chunks", None) or []

    for chunk in chunks:
        web = getattr(chunk, "web", None)
        if not web:
            continue
        raw_uri = getattr(web, "uri", "") or ""
        chunk_title = getattr(web, "title", "") or ""
        real_url = resolve_redirect_url(raw_uri, http_client)
        if not real_url or not is_valid_listing_url(real_url):
            continue
        found.append({
            "url": real_url,
            "source": detect_source(real_url),
            "title": chunk_title,
        })

    print(f"[{site_name}] {len(found)} URL(s) directe(s) extraite(s) du grounding.")
    return found, notes


def select_best_watches(
    client: genai.Client,
    verified_candidates: list[dict],
    search_notes: str,
    today_iso: str,
    today_fr: str,
    eur_chf: float,
) -> dict:
    """Passe 2 : Gemini analyse uniquement les vraies annonces vérifiées et sélectionne le Top 10 global."""
    candidates_json = json.dumps(verified_candidates, ensure_ascii=False, indent=2)

    prompt = f"""Nous sommes le {today_fr} ({today_iso}). Taux EUR/CHF du jour : {eur_chf}.
Tu es un expert en horlogerie vintage suisse pour Kura Vintage.

Voici la liste EXHAUSTIVE des vraies annonces actives récupérées et vérifiées aujourd'hui (chacune identifiée par son `candidate_id`) :
{candidates_json}

Notes brutes issues des recherches (pour t'aider sur les prix, dates et détails mentionnés) :
{search_notes[:8000]}

MISSION :
Sélectionne jusqu'à 10 MEILLEURES annonces parmi cette liste (ou moins s'il y a moins de 10 bons candidats pertinents).
- AUCUNE obligation d'équilibre entre les sites : choisis uniquement les meilleures opportunités globales.
- Critères : montres de poignet suisses vintage mécaniques (manuelles ou auto), cadran d'origine, formats portables (34-38 mm rondes, 24-30 mm de forme), budget cible < 300-400 CHF livré en Suisse (jusqu'à ~450 CHF si négociable sur Tutti/Anibis).
- Score équilibré : valorise autant les bonnes marges de revente en Suisse que les belles montres peu chères au fort rapport qualité-prix (y compris pour les proposer à des proches).
- Pour Catawiki (achat hors Suisse), intègre dans `landed_chf` : frais acheteur (9 % + 3 €), port assuré (~25-30 €), TVA suisse (8,1 %) et dédouanement (~25-30 CHF).
- RÈGLE ABSOLUE : N'invente AUCUNE annonce et AUCUNE URL. Chaque item doit référencer un `candidate_id` existant de la liste ci-dessus (sans doublon). Si une info (diamètre, prix exact) n'est pas visible, indique « à vérifier sur l'annonce ».

Retourne UNIQUEMENT un objet JSON valide respectant ce schéma exact :
{{
  "date": "{today_iso}",
  "label": "{today_fr}",
  "eur_chf": {eur_chf},
  "summary": "Sélection des meilleures annonces actives vérifiées (Ricardo.ch, Tutti.ch, Anibis.ch & Catawiki · relevé du {today_fr}).",
  "items": [
    {{
      "rank": 1,
      "candidate_id": 1,
      "brand": "Marque",
      "model": "Nom complet du modèle",
      "ref": "Référence ou calibre (ou 'À vérifier')",
      "period": "Années 1960",
      "specs": "Matériau · Diamètre · Mouvement · Détails clés",
      "current_bid_eur": "Prix ou enchère actuelle",
      "max_bid_eur": "Plafond ou cible d'achat conseillée",
      "landed_chf": "Coût estimé livré en Suisse en CHF",
      "resale_chf": "Valeur / revente estimée en Suisse en CHF",
      "verdict": "Top opportunité",
      "verdict_type": "top",
      "note": "Analyse concise : atouts, points à vérifier et conseil d'achat."
    }}
  ]
}}

Valeurs autorisées pour `verdict_type` : "top", "good", "watch", "tight".
"""

    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=prompt,
        config=types.GenerateContentConfig(
            temperature=0.2,
            response_mime_type="application/json",
        ),
    )
    return extract_json_block(response.text)


def main():
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("Variable d'environnement GEMINI_API_KEY manquante.")

    tz = ZoneInfo("Europe/Zurich")
    now = datetime.now(tz)
    today_iso = now.strftime("%Y-%m-%d")
    today_fr = format_date_fr(now)
    cutoff_iso = (now - timedelta(days=4)).strftime("%Y-%m-%d")
    eur_chf = get_eur_chf_rate()

    client = genai.Client(api_key=api_key)
    http_client = httpx.Client(headers=HEADERS, timeout=8.0)

    site_searches = [
        ("Ricardo.ch", "site:ricardo.ch/fr/a OR site:ricardo.ch/de/a montre vintage mécanique OR uhr vintage mechanisch"),
        ("Tutti.ch", "site:tutti.ch/de/vi OR site:tutti.ch/fr/vi uhr vintage mechanisch OR montre vintage mécanique"),
        ("Anibis.ch", "site:anibis.ch/fr/vi OR site:anibis.ch/de/vi montre vintage mécanique OR automatik uhr"),
        ("Catawiki", "site:catawiki.com/fr/l OR site:catawiki.com/en/l swiss vintage watch manual OR automatic no reserve"),
    ]

    raw_candidates = []
    notes_parts = []

    try:
        for site_name, site_query in site_searches:
            found, note_text = collect_site_candidates(
                client, http_client, site_name, site_query, cutoff_iso
            )
            raw_candidates.extend(found)
            if note_text:
                notes_parts.append(f"=== {site_name} ===\n{note_text}")

        seen_urls = set()
        verified_candidates = []
        for cand in raw_candidates:
            url = cand["url"]
            if url in seen_urls:
                continue
            seen_urls.add(url)

            is_alive, page_snippet = inspect_listing_page(url, http_client)
            if not is_alive:
                print(f"[Ignoré - 404/Clôturé] {url}")
                continue

            verified_candidates.append({
                "candidate_id": len(verified_candidates) + 1,
                "source": cand["source"],
                "url": url,
                "title": cand["title"],
                "page_snippet": page_snippet,
            })
    finally:
        http_client.close()

    print(f"Total candidats réels et vérifiés : {len(verified_candidates)}")
    if not verified_candidates:
        raise RuntimeError("Aucune URL d'annonce directe vérifiée trouvée aujourd'hui.")

    by_id = {c["candidate_id"]: c for c in verified_candidates}
    selected = select_best_watches(
        client,
        verified_candidates,
        "\n\n".join(notes_parts),
        today_iso,
        today_fr,
        eur_chf,
    )

    final_items = []
    used_ids = set()
    for item in selected.get("items", []):
        cid = item.get("candidate_id")
        if cid not in by_id or cid in used_ids:
            continue
        used_ids.add(cid)
        cand = by_id[cid]
        item.pop("candidate_id", None)
        item["rank"] = len(final_items) + 1
        item["source"] = cand["source"]
        item["url"] = cand["url"]
        final_items.append(item)

    if not final_items:
        raise ValueError("Aucun item valide après rattachement des URLs vérifiées.")

    new_day = {
        "date": today_iso,
        "label": today_fr,
        "eur_chf": eur_chf,
        "summary": selected.get(
            "summary",
            f"{len(final_items)} annonces actives vérifiées ({today_fr}).",
        ),
        "items": final_items,
    }

    existing = []
    if os.path.exists(DATA_FILE):
        with open(DATA_FILE, "r", encoding="utf-8") as f:
            loaded = json.load(f)
            if isinstance(loaded, list):
                existing = loaded

    merged = [d for d in existing if d.get("date") != today_iso]
    merged.append(new_day)
    merged.sort(key=lambda d: d.get("date", ""), reverse=True)
    merged = merged[:MAX_DAYS_HISTORY]

    with open(DATA_FILE, "w", encoding="utf-8") as f:
        json.dump(merged, f, ensure_ascii=False, indent=2)

    print(f"Mise à jour réussie pour {today_iso} ({len(final_items)} annonces réelles vérifiées).")


if __name__ == "__main__":
    main()
