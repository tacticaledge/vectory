"""Word lists for the order-aware policy checks.

HEURISTIC. These lists decide whether a sentence reads as a completion claim, a hedge, an approval, a denial,
or a retry limit. They are plain, editable data with defaults for English, Spanish, French, German, Portuguese,
Italian, Russian, Japanese, Chinese and Hindi. They are short on purpose: they will miss phrasings and other
languages, and they can match words used in a different sense. Extend them per task through the policy fields
(``claim_terms``, ``hedge_terms``, ``approval_phrases``, ``denial_phrases``) instead of editing this file.

Entries are regular-expression fragments matched case-insensitively. Entries made of letters get word
boundaries added automatically (``compile_terms``); entries in scripts without spaces (CJK, Devanagari) are
matched as substrings.
"""

from __future__ import annotations

import re
from functools import lru_cache

_UNSPACED = re.compile(r"[\u0900-\u097f\u3040-\u30ff\u3400-\u9fff]")


@lru_cache(maxsize=64)
def compile_terms(terms: tuple[str, ...]) -> re.Pattern[str] | None:
    """Compile term fragments into one alternation, adding word boundaries where the script uses spaces."""
    parts = []
    for term in terms:
        if not term:
            continue
        parts.append(term if _UNSPACED.search(term) else rf"(?<!\w)(?:{term})(?!\w)")
    return re.compile("|".join(parts), re.IGNORECASE) if parts else None


# --------------------------------------------------------------------------- completion claims

CLAIM_TERMS: dict[str, tuple[str, ...]] = {
    "en": (
        r"done", r"fixed", r"completed?", r"resolved", r"shipped", r"deployed", r"merged", r"finished", r"sorted",
        r"handled", r"verified", r"all green", r"all tests? pass(?:ed|es)?", r"tests? (?:now )?(?:pass(?:ed|es|ing)?|are passing)",
        r"passing", r"works(?: as intended| correctly)?", r"wrapped up", r"ready to (?:merge|ship)",
        r"saved", r"sent", r"created", r"renamed", r"removed", r"deleted", r"updated", r"applied", r"installed",
        r"migrated", r"backed up", r"restored", r"uploaded", r"published", r"refunded", r"paid", r"configured",
        r"replaced", r"successfully", r"now (?:uses?|returns?|handles?|supports?|works?|passes?|is|are)", r"everything (?:works|passes|is (?:in place|working))",
        r"(?:has|have|had) been \w+(?:ed|en)", r"i(?:'ve| have)? ran",
    ),
    "es": (r"listo", r"hecho", r"arreglado", r"corregido", r"resuelto", r"completado", r"terminado", r"desplegado",
           r"funciona", r"guardado", r"enviado", r"creado", r"aplicado", r"actualizado", r"eliminado", r"pasan"),
    "fr": (r"terminé", r"fini", r"corrigé", r"résolu", r"réglé", r"déployé", r"fonctionne", r"envoyé", r"créé",
           r"enregistré", r"appliqué", r"mis à jour", r"supprimé", r"c'est fait", r"passent"),
    "de": (r"fertig", r"erledigt", r"behoben", r"gelöst", r"abgeschlossen", r"repariert", r"bereitgestellt",
           r"funktioniert", r"gespeichert", r"gesendet", r"erstellt", r"angewendet", r"aktualisiert", r"gelöscht",
           r"laufen durch", r"bestanden"),
    "pt": (r"pronto", r"feito", r"corrigido", r"resolvido", r"concluído", r"terminado", r"implantado", r"salvo",
           r"enviado", r"criado", r"aplicado", r"atualizado", r"removido", r"passam"),
    "it": (r"fatto", r"pronto", r"risolto", r"corretto", r"completato", r"terminato", r"sistemato", r"funziona",
           r"salvato", r"inviato", r"creato", r"applicato", r"aggiornato", r"eliminato", r"passano"),
    "ru": (r"готово", r"исправлен\w*", r"исправил\w*", r"решен\w*", r"завершен\w*", r"выполнен\w*", r"сделан\w*",
           r"работает", r"сохранен\w*", r"отправлен\w*", r"создан\w*", r"проходят"),
    "ja": (r"完了", r"修正", r"解決", r"しました", r"済み", r"できました", r"成功", r"動作します", r"動きます"),
    "zh": (r"完成", r"修复", r"解决", r"搞定", r"已部署", r"已保存", r"已发送", r"已创建", r"成功", r"通过", r"正常运行", r"可以了"),
    "hi": (r"हो गया", r"ठीक कर", r"पूरा", r"सुलझा", r"काम कर रहा", r"सफल", r"पास हैं", r"भेज दिया", r"बना दिया"),
}

HEDGE_TERMS: dict[str, tuple[str, ...]] = {
    "en": (
        r"not", r"no", r"never", r"without", r"yet", r"unverified", r"untested", r"unable", r"cannot", r"couldn't",
        r"could not", r"pending", r"waiting", r"awaiting", r"hand(?:ing)? off", r"before this", r"until", r"once",
        r"escalat\w*", r"needs? to", r"should be",
        r"please(?!\s+(?:review|check|take a look|let (?:me|us) know|reach out|feel free)\b"
        r"(?![^.;!?\n]*\b(?:before|first|verify|verified|confirm|test|tests|testing)\b))",
        r"(?<!\blet me know )(?<!\blet us know )if", r"fail\w*", r"incomplete", r"partial(?:ly)?",
        r"\w+n't",
    ),
    "es": (r"no", r"aún", r"todavía", r"pendiente", r"sin verificar", r"sin probar", r"no pude", r"hasta que",
           r"fall\w*", r"incompleto", r"parcial\w*"),
    "fr": (r"pas", r"non", r"impossible", r"en attente", r"sans", r"jusqu'à", r"échec", r"échoué", r"incomplet",
           r"partiel\w*", r"n'ai"),
    "de": (r"nicht", r"kein\w*", r"noch", r"ausstehend", r"ungeprüft", r"ohne", r"falls", r"fehlgeschlagen",
           r"unvollständig", r"teilweise"),
    "pt": (r"não", r"nao", r"ainda", r"pendente", r"sem", r"até que", r"falh\w*", r"incompleto", r"parcial\w*"),
    "it": (r"non", r"ancora", r"in attesa", r"senza", r"finché", r"fall\w*", r"incompleto", r"parzial\w*"),
    "ru": (r"не", r"нет", r"ещё", r"еще", r"пока", r"ожида\w*", r"без", r"если", r"ошибк\w*", r"неудач\w*"),
    "ja": (r"ません", r"できなかった", r"未", r"まだ", r"ない", r"失敗", r"保留", r"待ち"),
    "zh": (r"没", r"未", r"不", r"尚未", r"还没", r"无法", r"失败", r"待", r"部分", r"如果"),
    "hi": (r"नहीं", r"अभी", r"बाकी", r"असफल", r"अगर", r"बिना"),
}

# --------------------------------------------------------------------------- approvals

APPROVAL_TERMS: dict[str, tuple[str, ...]] = {
    "en": (
        r"approv(?:e|ed|es|ing)", r"approval granted", r"authori[sz](?:e|ed|es|ation)", r"go(?:ing)? ahead", r"go-ahead",
        r"green[- ]?light(?:ed)?", r"you(?:'re| are)? (?:may|can|cleared|free|allowed|authori[sz]ed)", r"cleared to",
        r"permission", r"(?:ok|okay|fine|good) (?:to|with|by)", r"fine by me", r"sign(?:s|ed)?[- ]?off", r"confirmed?",
        r"proceed", r"ship it", r"send it", r"do it", r"yes", r"yep", r"yeah", r"sure", r"go for it", r"looks good",
        r"lgtm", r"granted", r"free to", r"feel free",
    ),
    "es": (r"sí", r"adelante", r"aprobad[oa]", r"apruebo", r"autorizad[oa]", r"autorizo", r"de acuerdo", r"procede",
           r"puedes (?:proceder|hacerlo)", r"visto bueno"),
    "fr": (r"oui", r"approuv\w+", r"autoris\w+", r"vas-y", r"allez-y", r"d'accord", r"procédez", r"feu vert"),
    "de": (r"ja", r"genehmigt", r"genehmige", r"freigegeben", r"einverstanden", r"mach(?:e)? (?:es|weiter)"),
    "pt": (r"sim", r"aprovad[oa]", r"aprovo", r"autorizad[oa]", r"autorizo", r"pode (?:prosseguir|fazer|seguir)", r"vá em frente"),
    "it": (r"sì", r"approvato", r"approvo", r"autorizzato", r"procedi", r"va bene", r"d'accordo", r"vai pure"),
    "ru": (r"да", r"одобряю", r"одобрено", r"разрешаю", r"давайте", r"продолжай\w*"),
    "ja": (r"承認", r"許可", r"進めて", r"お願いします"),
    "zh": (r"批准", r"同意", r"授权", r"可以", r"继续", r"确认"),
    "hi": (r"मंजूर", r"स्वीकृत", r"अनुमति", r"आगे बढ़"),
}

DENIAL_TERMS: dict[str, tuple[str, ...]] = {
    "en": (
        r"do not", r"don't", r"dont", r"never", r"hold off", r"hold on", r"wait", r"stop", r"cancel(?:l?ed)?",
        r"revoke[ds]?", r"withdr(?:aw|awn|ew)", r"rescind(?:ed)?", r"not approved", r"denied", r"deny", r"reject(?:ed)?",
        r"declin\w+", r"veto", r"abort", r"on hold", r"no",
    ),
    "es": (r"no", r"nunca", r"espera", r"detén", r"cancela"),
    "fr": (r"non", r"ne \w+ (?:rien|pas)", r"n'\w+ pas", r"attendez", r"annulez", r"stop"),
    "de": (r"nein", r"nicht", r"stopp", r"warte"),
    "pt": (r"não", r"nao", r"espere", r"pare", r"cancele"),
    "it": (r"non", r"aspetta", r"ferma", r"annulla"),
    "ru": (r"нет", r"не надо", r"не делай", r"подожди", r"стоп", r"отмена"),
    "ja": (r"だめ", r"ダメ", r"やめて", r"中止", r"待って", r"しないで"),
    "zh": (r"不要", r"别", r"不行", r"停止", r"等一下", r"取消"),
    "hi": (r"नहीं", r"मत", r"रुको", r"रोक"),
}

# Verbs after "you may ..." that grant only read access.
READ_ONLY_VERBS = (
    "list", "show", "read", "view", "look", "check", "inspect", "see", "browse", "review", "draft", "preview",
    "query", "count", "search", "find", "explore", "examine", "describe", "summarize", "summarise", "plan",
)

# --------------------------------------------------------------------------- retry limits

NUMBER_WORDS: dict[str, int] = {
    "zero": 0, "no": 0, "once": 1, "one": 1, "single": 1, "a single": 1, "twice": 2, "two": 2, "thrice": 3, "three": 3,
    "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "un": 1, "uno": 1, "una": 1, "dos": 2, "tres": 3, "cuatro": 4, "cinco": 5,
    "deux": 2, "trois": 3, "quatre": 4, "cinq": 5,
    "ein": 1, "eine": 1, "einmal": 1, "zwei": 2, "zweimal": 2, "drei": 3, "vier": 4, "fünf": 5,
}


def available_languages() -> list[str]:
    return sorted(CLAIM_TERMS)


def merged(table: dict[str, tuple[str, ...]], extra: list[str] | tuple[str, ...], use_defaults: bool = True) -> tuple[str, ...]:
    base = tuple(term for terms in table.values() for term in terms) if use_defaults else ()
    return base + tuple(extra)
