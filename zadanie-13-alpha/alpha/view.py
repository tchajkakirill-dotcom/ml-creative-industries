"""Как ответ /rank показывается человеку: таблица карточек, источники, что делать дальше.

Используется и в alpha/client.py (музыкант работает с сервисом из консоли), и в record_demo.py (запись показа).
"""


def hit_text(v):
    return {True: "да", False: "нет", None: "—"}[v]


def card_lines(body, sources=False):
    lines = [f"  status {body['status']}, outcome {body['outcome']}: {body['outcome_message']}"]
    if body["results"]:
        lines.append(f"  {'стр':>3}  {'трек':<28} {'жанр (источник)':<22} {'score':>8}  {'хит':<3}  {'место':<6}  "
                     f"доля хитов жанра")
    for c in body["results"]:
        place = c["rank_in_genre"] or (f"верс.{c['version_of_row']}" if c["version_of_row"] else "—")
        genre = f"{c['genre_used'] or '?'} ({c['genre_source']})"
        score = f"{c['score']:.4f}" if c["score"] is not None else "—"
        lines.append(f"  {c['row_id']:>3}  {c['track_name'][:28]:<28} {genre:<22} {score:>8}  "
                     f"{hit_text(c['potential_hit']):<3}  {str(place):<6}  {c['genre_hit_rate']}")
        if sources:
            for a in c["assumptions"]:
                lines.append(f"       предположение: {a}")
    for r in body["rejected"]:
        if r["reason"] == "invalid_fields":
            lines.append(f"  {r['row_id']:>3}  не в выдаче: ошибки в полях")
            lines.extend(f"       {e['message']}" for e in r["errors"])
        else:
            lines.append(f"  {r['row_id']:>3}  не в выдаче: {r['reason']} — {r.get('message', '')}")
    for w in body["warnings"]:
        lines.append(f"  внимание ({w['code']}): {w['message']}")
    lines.append(f"  дальше: {body['what_you_can_do']}")
    return lines
