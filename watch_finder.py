import json
import os
import re
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo
from google import genai
from google.genai import types

DATA_FILE = "data.json"
MAX_DAYS_HISTORY = 60

MOIS_FR = {
    1: "janv.", 2: "févr.", 3: "mars", 4: "avr.",
    5: "mai", 6: "juin", 7: "juil.", 8: "août",
    9: "sept.", 10: "oct.", 11: "nov.", 12: "déc."
}


def format_date_fr(dt: datetime) -> str:
    return f"{dt.day} {MOIS_FR[dt.month]} {dt.year}"


def extract_json_block(text: str) -> dict:
    cleaned = text.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*\})\s*```", cleaned, re.DOTALL)
    if fence_match:
        cleaned = fence_match.group(1)
    else:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end != -1:
            cleaned = cleaned[start : end + 1]
    return json.loads(cleaned)


def build_prompt(today_iso: str, today_fr: str, cutoff_iso: str) -> str:
    return f"""Nous sommes le {today_fr} ({today_iso}).
Recherche via Google Search les 10 meilleures annonces ACTIVES et RÉCENTES de montres de poignet suisses vintage mécaniques pour un budget total inférieur à 300-400 CHF livré en Suisse (jusqu'à ~450 CHF si négociable sur Tutti/Anibis).

RÈGLES DE FRAÎCHEUR ET SOURCES (STRICTES) :
1. Utilise impérativement l'opérateur `after:{cutoff_iso}` dans tes recherches pour ne remonter que des annonces publiées ou actives au cours des derniers jours.
2. En priorité : Ricardo.ch, Tutti.ch et Anibis.ch (prix en CHF, zéro douane/TVA d'importation, annonces actives plusieurs jours).
3. Sur Catawiki : n'inclus un lot que s'il a été publié/indexé dans les dernières 48 heures ET que son extrait confirme explicitement une clôture encore ouverte dans au moins 2 jours (jamais de lot déjà terminé ou clôturé).
4. Vérifie le taux EUR/CHF actuel du jour via recherche.

CRITÈRES TECHNIQUES & MARQUES :
- Montres de poignet suisses mécaniques (remontage manuel ou automatique) avec cadran d'origine (pas de redial).
- Formats portables : 34-38 mm hors couronne pour les montres rondes, 24-30 mm de large pour les montres de forme.
- Marques ciblées : Longines, Omega, Zenith, Eterna, Tissot, Certina, Rado, Enicar, Cyma, Marvin, Roamer, Nivada, Mido, Zodiac, Wyler, Edox, etc.

CRITÈRES DE SCORE ÉQUILIBRÉS :
- Valorise autant les bonnes marges de revente en Suisse que les belles montres peu chères pour leur qualité horlogère ou leur design (excellent rapport qualité-prix, y compris pour les proposer à des proches sans chercher uniquement le profit maximal).
- Pour tout achat hors Suisse (ex. Catawiki), intègre dans `landed_chf` : commission acheteur (9 % + 3 €), port assuré (~25-30 €), TVA suisse (8,1 %) et frais de dédouanement transporteur (~25-30 CHF).

FORMAT DE SORTIE OBLIGATOIRE :
Retourne UNIQUEMENT un objet JSON valide (sans texte avant ni après) respectant exactement ce schéma :
{{
  "date": "{today_iso}",
  "label": "{today_fr}",
  "eur_chf": 0.93,
  "summary": "10 annonces actives et fraîches (Ricardo.ch, Tutti.ch, Anibis.ch & Catawiki · relevé du {today_fr}).",
  "items": [
    {{
      "rank": 1,
      "source": "Ricardo.ch",
      "brand": "Omega",
      "model": "Nom complet du modèle",
      "ref": "Référence ou calibre",
      "period": "Années 1960",
      "specs": "Matériau · Diamètre · Mouvement · Détails clés",
      "current_bid_eur": "Prix ou enchère actuelle",
      "max_bid_eur": "Plafond ou cible d'achat conseillée",
      "landed_chf": "Coût estimé livré en Suisse en CHF",
      "resale_chf": "Valeur / revente estimée en Suisse en CHF",
      "verdict": "Top opportunité",
      "verdict_type": "top",
      "note": "Analyse concise : atouts, points à vérifier et conseil d'achat.",
      "url": "https://..."
    }}
  ]
}}

Valeurs autorisées pour `verdict_type` : "top", "good", "watch", "tight".
"""


def main():
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("Variable d'environnement GEMINI_API_KEY manquante.")

    tz = ZoneInfo("Europe/Zurich")
    now = datetime.now(tz)
    today_iso = now.strftime("%Y-%m-%d")
    today_fr = format_date_fr(now)
    cutoff_iso = (now - timedelta(days=4)).strftime("%Y-%m-%d")

    client = genai.Client(api_key=api_key)
    prompt = build_prompt(today_iso, today_fr, cutoff_iso)

    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt,
        config=types.GenerateContentConfig(
            tools=[{"google_search": {}}],
            temperature=0.2,
        ),
    )

    new_day = extract_json_block(response.text)
    new_day["date"] = today_iso
    new_day.setdefault("label", today_fr)

    if not isinstance(new_day.get("items"), list) or len(new_day["items"]) == 0:
        raise ValueError("Le JSON retourné par Gemini ne contient aucun item valide.")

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

    print(f"Mise à jour réussie pour {today_iso} ({len(new_day['items'])} annonces).")


if __name__ == "__main__":
    main()
