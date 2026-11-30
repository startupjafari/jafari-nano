#!/usr/bin/env python3
"""Phase 0 embedder spike: static (model2vec-style) vs small transformer encoders on CPU.

Measures per embedder: load time, RSS increase, single-query latency, passage throughput,
and a retrieval PILOT (24 passages, 32 paraphrased queries incl. 8 cross-lingual RU<->EN).
Each embedder runs in its own subprocess so RSS numbers do not mix.

Only numpy + tokenizers + onnxruntime (already present), no model2vec/sentence-transformers:
the static embedder is implemented directly (tokenize -> table lookup -> mean -> L2 norm),
which is also what a Rust implementation would do.

Usage:  taskset -c 0,2 python3 embed_bench.py           (2 physical cores, as in Profile A)
Output: results/embedders.json
"""
from __future__ import annotations

import json
import os
import pathlib
import statistics
import struct
import subprocess
import sys
import time

HERE = pathlib.Path(__file__).parent
EMB = pathlib.Path(os.environ.get("JN_HOME", pathlib.Path.home() / ".cache/jafari-nano")) / "embedders"

PASSAGES = {
    "p01": "Байкал — самое глубокое озеро на планете: его максимальная глубина превышает 1600 метров. В нём содержится около двадцати процентов мировых запасов пресной поверхностной воды.",
    "p02": "Фотосинтез — процесс, при котором растения на свету превращают углекислый газ и воду в глюкозу, выделяя кислород.",
    "p03": "Алматы — крупнейший город Казахстана, расположенный у подножия гор Заилийского Алатау. До 1997 года он был столицей страны.",
    "p04": "Чтобы сбросить пароль в приложении, откройте экран входа, нажмите «Забыли пароль?» и следуйте инструкции из письма, которое придёт на вашу почту.",
    "p05": "Гарантийный срок на ноутбуки составляет 24 месяца с даты покупки. Для обращения по гарантии сохраните кассовый чек.",
    "p06": "Литий-ионные аккумуляторы лучше хранить заряженными примерно на 40–60 процентов при комнатной температуре: это замедляет их износ.",
    "p07": "Пушкин родился в Москве в 1799 году. Его роман в стихах «Евгений Онегин» считается одним из главных произведений русской литературы.",
    "p08": "Для приготовления плова рис промывают несколько раз, а мясо с морковью и луком сначала обжаривают в казане.",
    "p09": "Офис компании работает с понедельника по пятницу с 9:00 до 18:00, в субботу — до 14:00, воскресенье — выходной.",
    "p10": "Квантование нейросети уменьшает разрядность весов, например с 16 до 4 бит, что сокращает объём памяти и ускоряет вычисления на процессоре.",
    "p11": "Возврат товара надлежащего качества возможен в течение 14 дней, если сохранены упаковка и товарный вид.",
    "p12": "Марс называют Красной планетой из-за оксида железа на его поверхности. Сутки на Марсе длятся около 24 часов 40 минут.",
    "p13": "The Great Wall of China stretches for thousands of kilometres and was built over many centuries to protect against northern invasions.",
    "p14": "To update the firmware, connect the device to Wi-Fi, open Settings, choose System and tap Check for updates.",
    "p15": "Regular aerobic exercise such as brisk walking strengthens the heart and lowers blood pressure.",
    "p16": "Python lists are mutable, which means their elements can be changed after creation, while tuples are immutable.",
    "p17": "The shipping fee is waived for orders above 50 dollars; smaller orders are charged a flat rate of 5 dollars.",
    "p18": "Honey never spoils if it is sealed properly, thanks to its low moisture content and natural acidity.",
    "p19": "A solar eclipse happens when the Moon passes between the Earth and the Sun and blocks the sunlight.",
    "p20": "Employees can carry over up to five unused vacation days into the next calendar year.",
    "p21": "SQLite stores an entire database in a single file and needs no separate server process.",
    "p22": "Coffee plants grow best at high altitudes in tropical climates with steady rainfall.",
    "p23": "The Eiffel Tower was completed in 1889 for the World's Fair held in Paris.",
    "p24": "Backups should follow the 3-2-1 rule: three copies of data, on two different media, with one copy off-site.",
}
# Queries are deliberately paraphrased (low word overlap with the passage).
QUERIES = [
    ("q01", "mono", "p01", "Какой водоём в мире самый глубокий?"),
    ("q02", "mono", "p02", "Как зелёные растения получают питание от солнечного света?"),
    ("q03", "mono", "p03", "Какой город был главным в Казахстане до переноса столицы?"),
    ("q04", "mono", "p04", "Не могу войти в аккаунт, забыл код доступа — что делать?"),
    ("q05", "mono", "p05", "Сколько действует гарантия на портативный компьютер?"),
    ("q06", "mono", "p06", "Как правильно хранить батарею телефона, чтобы она дольше прожила?"),
    ("q07", "mono", "p07", "Кто написал «Евгения Онегина» и где он появился на свет?"),
    ("q08", "mono", "p08", "Рецепт узбекского блюда из риса и баранины"),
    ("q09", "mono", "p09", "Во сколько вы открываетесь в выходные?"),
    ("q10", "mono", "p10", "Как уменьшить размер модели, чтобы она быстрее работала без видеокарты?"),
    ("q11", "mono", "p11", "Можно ли сдать обратно покупку, если она не подошла?"),
    ("q12", "mono", "p12", "Почему четвёртая планета от Солнца рыжего цвета?"),
    ("q13", "mono", "p13", "Which ancient fortification was built to defend China from the north?"),
    ("q14", "mono", "p14", "How do I install the latest software version on my gadget?"),
    ("q15", "mono", "p15", "What kind of physical activity is good for cardiovascular health?"),
    ("q16", "mono", "p16", "What is the difference between a list and a tuple in Python?"),
    ("q17", "mono", "p17", "Do I have to pay for delivery?"),
    ("q18", "mono", "p18", "Does honey ever go bad?"),
    ("q19", "mono", "p19", "Why does it get dark in the daytime when the moon covers the sun?"),
    ("q20", "mono", "p20", "Can I transfer leftover holidays to next year?"),
    ("q21", "mono", "p21", "Which embedded database keeps everything in one file?"),
    ("q22", "mono", "p22", "Where does coffee grow best?"),
    ("q23", "mono", "p23", "When was the famous Paris tower finished?"),
    ("q24", "mono", "p24", "What is a good strategy for keeping copies of my data safe?"),
    ("x01", "cross", "p01", "Which lake is the deepest on Earth?"),
    ("x02", "cross", "p07", "Where was Pushkin born?"),
    ("x03", "cross", "p11", "How many days do I have to return an item?"),
    ("x04", "cross", "p09", "What are the office opening hours?"),
    ("x05", "cross", "p14", "Как обновить прошивку устройства?"),
    ("x06", "cross", "p21", "Какая база данных хранит всё в одном файле без сервера?"),
    ("x07", "cross", "p23", "Когда построили Эйфелеву башню?"),
    ("x08", "cross", "p17", "Сколько стоит доставка небольшого заказа?"),
]
LONG_PASSAGE = " ".join(PASSAGES.values())  # ~600-900 tokens, truncated by each model's limit

EMBEDDERS = {
    "blink-multilingual-64M-int8": dict(kind="static", dir="blink-multilingual-64M-int8"),
    "multilingual-e5-small-qint8": dict(kind="onnx", dir="multilingual-e5-small", model="onnx/model_qint8_avx512_vnni.onnx",
                                        tokenizer="onnx/tokenizer.json", pooling="mean", max_len=512,
                                        q_prefix="query: ", p_prefix="passage: "),
    "granite-embedding-97m-r2-quint8": dict(kind="onnx", dir="granite-embedding-97m-r2", model="onnx/model_quint8_avx2.onnx",
                                            tokenizer="tokenizer.json", pooling="cls", max_len=512,
                                            q_prefix="", p_prefix=""),
}


def rss_mib() -> float:
    for line in open("/proc/self/status"):
        if line.startswith("VmRSS"):
            return int(line.split()[1]) / 1024
    return 0.0


class Static:
    def __init__(self, cfg, threads):
        import numpy as np
        from tokenizers import Tokenizer
        d = EMB / cfg["dir"]
        self.tok = Tokenizer.from_file(str(d / "tokenizer.json"))
        path = d / "model.safetensors"
        with open(path, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(n))
        meta = hdr["embeddings"]
        assert meta["dtype"] == "I8"
        start, end = meta["data_offsets"]
        self.table = np.memmap(path, dtype=np.int8, mode="r", offset=8 + n + start, shape=tuple(meta["shape"]))
        self.np = np

    def encode(self, texts, kind):
        np = self.np
        out = []
        for enc in self.tok.encode_batch(texts, add_special_tokens=False):
            ids = enc.ids or [0]
            v = self.table[ids].astype(np.float32).mean(axis=0)
            out.append(v / (np.linalg.norm(v) + 1e-12))
        return np.stack(out)


class Onnx:
    def __init__(self, cfg, threads, arena=True):
        import numpy as np
        import onnxruntime as ort
        from tokenizers import Tokenizer
        d = EMB / cfg["dir"]
        self.cfg = cfg
        self.tok = Tokenizer.from_file(str(d / cfg["tokenizer"]))
        self.tok.enable_truncation(cfg["max_len"])
        self.tok.enable_padding()
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
        so.enable_cpu_mem_arena = arena  # the arena keeps peak activation memory resident
        self.sess = ort.InferenceSession(str(d / cfg["model"]), so, providers=["CPUExecutionProvider"])
        self.inputs = {i.name for i in self.sess.get_inputs()}
        self.np = np

    def encode(self, texts, kind):
        np = self.np
        prefix = self.cfg["q_prefix"] if kind == "query" else self.cfg["p_prefix"]
        encs = self.tok.encode_batch([prefix + t for t in texts])
        ids = np.array([e.ids for e in encs], dtype=np.int64)
        mask = np.array([e.attention_mask for e in encs], dtype=np.int64)
        feed = {"input_ids": ids, "attention_mask": mask}
        if "token_type_ids" in self.inputs:
            feed["token_type_ids"] = np.zeros_like(ids)
        hidden = self.sess.run(None, feed)[0]
        if self.cfg["pooling"] == "cls":
            v = hidden[:, 0]
        else:
            m = mask[..., None].astype(np.float32)
            v = (hidden * m).sum(1) / m.sum(1)
        return v / np.linalg.norm(v, axis=1, keepdims=True)


def run_one(name: str, threads: int, arena: bool = True) -> dict:
    import numpy as np
    cfg = EMBEDDERS[name]
    rss0 = rss_mib()
    t = time.perf_counter()
    model = Static(cfg, threads) if cfg["kind"] == "static" else Onnx(cfg, threads, arena)
    model.encode(["warm up"], "query")
    load_s = time.perf_counter() - t
    rss_loaded = rss_mib() - rss0
    # Single-query latency (what the router / semantic cache / retrieval pay per request).
    lat = []
    for _ in range(3):
        for _, _, _, q in QUERIES:
            t = time.perf_counter()
            model.encode([q], "query")
            lat.append((time.perf_counter() - t) * 1000)
    rss_queries = rss_mib() - rss0
    # Passage throughput: 64 long passages in batches of 8.
    batch = [LONG_PASSAGE] * 8
    t = time.perf_counter()
    for _ in range(8):
        model.encode(batch, "passage")
    docs_s = 64 / (time.perf_counter() - t)
    # Retrieval pilot.
    pids = list(PASSAGES)
    P = model.encode([PASSAGES[p] for p in pids], "passage")
    Q = model.encode([q for *_, q in QUERIES], "query")
    sims = Q @ P.T
    per = {"mono": [], "cross": []}
    for (qid, kind, target, _), row in zip(QUERIES, sims):
        rank = [pids[i] for i in np.argsort(-row)].index(target) + 1
        per[kind].append(rank)
    def summ(ranks):
        return {"n": len(ranks), "recall@1": round(sum(r == 1 for r in ranks) / len(ranks), 3),
                "recall@3": round(sum(r <= 3 for r in ranks) / len(ranks), 3),
                "mrr": round(sum(1 / r for r in ranks) / len(ranks), 3)}
    return {"embedder": name, "threads": threads, "ort_mem_arena": arena if cfg["kind"] == "onnx" else None,
            "load_s": round(load_s, 3),
            "rss_increase_mib": {"after_load": round(rss_loaded, 1), "after_queries": round(rss_queries, 1),
                                 "after_long_batches": round(rss_mib() - rss0, 1)},
            "query_latency_ms_median": round(statistics.median(lat), 2),
            "query_latency_ms_p95": round(sorted(lat)[int(len(lat) * 0.95)], 2),
            "long_passage_docs_per_s": round(docs_s, 2),
            "retrieval_pilot": {"mono": summ(per["mono"]), "cross_lingual": summ(per["cross"]),
                                "all": summ(per["mono"] + per["cross"])}}


def main():
    if len(sys.argv) == 4:  # child mode
        print(json.dumps(run_one(sys.argv[1], int(sys.argv[2]), sys.argv[3] == "arena")))
        return
    results = []
    runs = [(n, t, a) for n in EMBEDDERS for t in (1, 2) for a in ("arena", "noarena")
            if not (EMBEDDERS[n]["kind"] == "static" and (t == 2 or a == "noarena"))]  # static: 1 config
    for name, threads, arena in runs:
        if True:
            r = subprocess.run([sys.executable, __file__, name, str(threads), arena], capture_output=True, text=True)
            rec = json.loads(r.stdout) if r.returncode == 0 else {"embedder": name, "threads": threads,
                                                                  "error": r.stderr[-800:]}
            results.append(rec)
            print(json.dumps(rec, ensure_ascii=False), flush=True)
    sys.path.insert(0, str(HERE))
    import harness
    out = {"note": "PILOT: 24 passages / 32 paraphrased queries; latency in Python (Rust will differ)",
           "cpu_affinity": sorted(os.sched_getaffinity(0)), "env": harness.environment(),
           "host_noise": harness.host_noise(), "results": results}
    (HERE / "results" / "embedders.json").write_text(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
