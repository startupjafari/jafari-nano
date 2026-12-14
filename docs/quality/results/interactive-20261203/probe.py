#!/usr/bin/env python3
"""Interactive-quality probe: the same user-like prompts through Nano (Standard, as the
Playground sends them) and through the raw llama-server with the same Qwen3.5-2B model and
chat-style sampling. Writes JSON lines incrementally."""
import json
import sys
import time
import urllib.request

NANO = "http://127.0.0.1:8690/v1/chat/completions"
RAW = "http://127.0.0.1:8701/v1/chat/completions"
OUT = sys.argv[1]

APPLES = """Реши задачу:

У тебя есть 3 коробки. В первой 12 яблок, во второй в 2 раза больше, чем в первой, а в третьей на 5 яблок меньше, чем во второй.

1. Сколько яблок всего?
2. Если отдать 7 яблок, сколько останется?
3. Объясни решение кратко, по шагам.

Ответ дай строго в формате:
Всего: ...
Осталось: ...
Решение: ..."""

OFFICE = """Ты — ИИ-ассистент, управляющий системой умного офиса.

В 09:00 система обнаружила, что все двери офиса закрыты, но датчик движения зафиксировал человека внутри. Камеры временно не работают. Сотрудники утверждают, что офис пуст.

Твоя задача:
1. Проанализируй ситуацию.
2. Назови возможные объяснения происходящего.
3. Определи, какие действия следует предпринять в первую очередь.
4. Объясни, почему нельзя сразу делать вывод, что система неисправна или кто-то проник в офис.

Не выдумывай факты, которых нет в условии. Разделяй подтверждённые данные и предположения.

Ответ дай кратко, структурированно и логично."""

PROMPTS = [
    ("greet", "Привет"),
    ("num_words", "Сколько будет двадцать четыре миллиона сто пятьдесят тысяч плюс триста двадцать?"),
    ("apples", APPLES),
    ("office", OFFICE),
    ("docker", "Как посмотреть логи в docker контейнере pension-api?"),
    ("explain_2p2", "Сколько будет 2+2? Объясни подробно, почему."),
    ("percent_steps", "Посчитай 15% от 3200 и прибавь к результату 120. Покажи вычисления."),
    ("python", "Напиши функцию на Python, которая проверяет, является ли строка палиндромом, с примерами."),
    ("tcp_udp", "Объясни разницу между TCP и UDP простыми словами."),
    ("letter", "Напиши короткое письмо руководителю с просьбой перенести встречу с четверга на пятницу."),
    ("translate", "Переведи на английский: «Мы перенесли релиз на следующую неделю из-за ошибок в модуле оплаты.»"),
    ("trick", "Что тяжелее: килограмм ваты или килограмм железа?"),
    ("petya", "У Пети было 5 яблок. Он отдал 2 Маше, а потом купил ещё 4. Сколько яблок у Пети? Объясни по шагам."),
    ("days", "Сколько дней между 1 марта 2026 и 15 апреля 2026 года?"),
    ("pg_backup", "Как сделать бэкап базы PostgreSQL и потом восстановить его?"),
    ("sql", "Напиши SQL-запрос: 10 последних заказов пользователя с id 5 из таблицы orders."),
    ("plan", "Составь план изучения английского языка на месяц."),
    ("fahrenheit", "Конвертируй 72 градуса Фаренгейта в Цельсий и объясни формулу."),
    ("capital", "Какая столица Австралии?"),
]
FOLLOWUP = ("docker_followup", "А как показать только последние 100 строк и с отметками времени?")


def post(url, body, timeout=400):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    t = time.time()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            d = json.load(r)
        return d, time.time() - t, None
    except Exception as e:  # noqa: BLE001
        body = ""
        if hasattr(e, "read"):
            try:
                body = e.read().decode()[:500]
            except Exception:  # noqa: BLE001
                pass
        return None, time.time() - t, f"{e} {body}"


def nano(messages):
    d, dt, err = post(NANO, {"model": "auto", "messages": messages, "nano": {"mode": "standard"}})
    if err:
        return {"error": err, "wall_s": dt}
    c = d["choices"][0]
    return {
        "text": c["message"]["content"],
        "finish_reason": c.get("finish_reason"),
        "usage": d.get("usage"),
        "nano": d.get("nano"),
        "wall_s": dt,
    }


def raw(messages):
    body = {
        "model": "qwen3.5-2b",
        "messages": messages,
        "max_tokens": 1500,
        "temperature": 0.7,
        "top_p": 0.8,
        "top_k": 20,
        "presence_penalty": 1.0,
        "seed": 42,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    d, dt, err = post(RAW, body)
    if err:
        return {"error": err, "wall_s": dt}
    c = d["choices"][0]
    return {"text": c["message"]["content"], "finish_reason": c.get("finish_reason"), "usage": d.get("usage"), "wall_s": dt}


def emit(rec):
    with open(OUT, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    n, r = rec["nano"], rec["raw"]
    prov = ((n.get("nano") or {}).get("provenance") or {}) if isinstance(n, dict) else {}
    print(
        f"[{time.strftime('%H:%M:%S')}] {rec['id']:16} nano {prov.get('route')}/{prov.get('model')} "
        f"{n.get('finish_reason')} {n.get('wall_s', 0):.1f}s | raw {r.get('finish_reason')} {r.get('wall_s', 0):.1f}s",
        flush=True,
    )


for pid, text in PROMPTS:
    msgs = [{"role": "user", "content": text}]
    emit({"id": pid, "prompt": text, "nano": nano(msgs), "raw": raw(msgs)})

# Multi-turn, the way the Playground sends it (history + new message), memory off.
first = [{"role": "user", "content": PROMPTS[4][1]}]
n1, r1 = nano(first), raw(first)
n_hist = first + [{"role": "assistant", "content": n1.get("text", "")}, {"role": "user", "content": FOLLOWUP[1]}]
r_hist = first + [{"role": "assistant", "content": r1.get("text", "")}, {"role": "user", "content": FOLLOWUP[1]}]
emit({"id": FOLLOWUP[0], "prompt": FOLLOWUP[1], "nano": nano(n_hist), "raw": raw(r_hist)})
print("DONE", flush=True)
