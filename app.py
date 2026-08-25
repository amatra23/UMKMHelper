"""
Dapur Bu Sari — Asisten Customer Service AI (WizAI AI Builder Challenge, Option 1)

Prototipe asisten WhatsApp untuk UMKM Indonesia: menjawab pertanyaan produk, harga,
ongkir, pembayaran, dan status pesanan secara otomatis, lalu mengoper ke admin manusia
begitu percakapan butuh keputusan orang.

Alur satu balasan:

    pesan pelanggan
        |
        v
    [1] ROUTER (LLM, output JSON)
        maksud pesan, produk + jumlah, nomor order, perlu admin?, dan
        pertanyaan yang ditulis ulang jadi mandiri
        |
        v
    [2] TOOL DETERMINISTIK (Python murni)
        build_quote()   -> total belanja dari harga asli di katalog
        orders.lookup() -> status pesanan (mock API kurir)
        |
        v
    [3] RETRIEVAL BERSKOR (Chroma + Gemini embedding)
        ambil info toko yang relevan, buang skor di bawah ambang
        |
        v
    [4] PENULIS BALASAN (LLM, streaming)
        merangkai kalimat WhatsApp-an dari fakta di atas

Pembagian ini yang bikin jawabannya tidak kaku tapi tetap tidak ngarang:
angka datang dari Python, gaya bahasa datang dari LLM.

Tampilannya sengaja bersih: yang kelihatan cuma chat, seperti yang dilihat pelanggan.
Semua jejak teknis (router, skor retrieval, latensi) dicatat di belakang layar dan
dikeluarkan lewat tombol "Unduh laporan sesi" — lihat build_report().

Data toko ada di kb.py (katalog + kebijakan) dan orders.py (simulasi tracking).

Jalankan lokal:
    pip install -r requirements.txt
    streamlit run app.py

Deploy gratis:
    push folder ini ke repo GitHub publik, lalu deploy di share.streamlit.io.
    Simpan GEMINI_API_KEY di menu Secrets supaya kolom API key tidak muncul sama sekali.
"""

from __future__ import annotations

import concurrent.futures
import json
import re
import time
from datetime import datetime

import streamlit as st
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings

import orders as orders_mod
from kb import KB_ENTRIES, PRODUCT_NAMES, PRODUCTS, build_quote, catalog_markdown, format_rupiah
from orders import MOCK_ORDERS

# ---------------------------------------------------------------------------
# Konfigurasi
# ---------------------------------------------------------------------------

BUSINESS_NAME = "Dapur Bu Sari"
ASSISTANT_NAME = "Sari"
EMBEDDING_MODEL = "models/gemini-embedding-001"
MODEL_CHOICES = [
    "gemini-3.6-flash",       # default: cepat, murah, cukup pintar untuk CS
    "gemini-3.5-flash",
    "gemini-3.5-flash-lite",  # paling hemat, cocok kalau volume chat besar
]
# Catatan: di model Gemini 3.x, parameter temperature/top_p sudah deprecated dan
# bisa diabaikan server. Makanya konsistensi router tidak digantungkan ke suhu 0 —
# formatnya dipaksa lewat prompt + parser JSON yang toleran + fallback regex.

TOP_K = 4
MIN_RELEVANCE = 0.30
REQUEST_TIMEOUT_SECONDS = 25
SMALL_TALK_INTENTS = {"sapaan", "lain"}

# Asumsi untuk proyeksi dampak bisnis di laporan. Ubah di sini kalau tokonya beda skala.
ASUMSI = {
    "chat_per_hari": 120,
    "menit_per_chat": 4,          # waktu admin membalas satu chat secara manual
    "biaya_admin_per_jam": 25_000,
    "rasio_otomatis": 0.78,       # porsi chat yang tidak butuh penilaian manusia
    "rasio_chat_hilang": 0.12,    # chat yang batal karena telat dibalas
    "nilai_order_rata2": 95_000,
    "konversi_chat_selamat": 0.25,
}

FALLBACK_REPLY = (
    "Maaf kak, koneksi ke sistem lagi lemot 🙏 Chat kakak sudah masuk antrian, "
    "admin bantu balas manual sebentar lagi ya."
)


# ---------------------------------------------------------------------------
# Utilitas
# ---------------------------------------------------------------------------

def run_with_timeout(fn, *args, timeout=REQUEST_TIMEOUT_SECONDS, **kwargs):
    """Jalankan fn di thread terpisah supaya network hang jadi error yang bisa ditangkap."""
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
        return executor.submit(fn, *args, **kwargs).result(timeout=timeout)


def format_history(messages: list, max_turns: int = 6) -> str:
    recent = messages[-max_turns:]
    if not recent:
        return "(belum ada riwayat)"
    return "\n".join(
        f"{'Pelanggan' if m['role'] == 'user' else 'Kamu'}: {m['content']}" for m in recent
    )


def _parse_json_blob(text) -> dict | None:
    if not text:
        return None
    if isinstance(text, list):
        text = "".join(part.get("text", "") if isinstance(part, dict) else str(part) for part in text)
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        return None
    try:
        data = json.loads(match.group(0))
        return data if isinstance(data, dict) else None
    except json.JSONDecodeError:
        return None


def get_llm(api_key: str, model: str, temperature: float = 0.6):
    return ChatGoogleGenerativeAI(
        model=model,
        google_api_key=api_key,
        temperature=temperature,
        timeout=REQUEST_TIMEOUT_SECONDS,
    )


# ---------------------------------------------------------------------------
# [1] Router — memahami maksud pesan
# ---------------------------------------------------------------------------

ROUTER_TEMPLATE = """Kamu modul pemahaman pesan untuk asisten WhatsApp UMKM makanan Indonesia.
Baca pesan terakhir pelanggan (pakai riwayat sebagai konteks) lalu keluarkan SATU objek JSON. Jangan tulis apa pun selain JSON.

Produk yang dijual toko: {product_names}

Skema:
{{
  "intent": "sapaan|produk|harga|hitung_total|ongkir|pembayaran|status_pesanan|order_baru|komplain|lain",
  "search_query": "pertanyaan pelanggan yang ditulis ulang jadi kalimat mandiri dan lengkap, bahasa Indonesia baku",
  "items": [{{"produk": "nama produk dari daftar", "qty": 2}}],
  "order_id": "digit saja atau null",
  "butuh_admin": false,
  "bahasa": "id"
}}

Aturan:
- search_query harus bisa dimengerti tanpa riwayat. "kalau beli 5 berapa" setelah bahas rendang -> "harga 5 pack rendang beku 500g".
- Perbaiki typo dan singkatan: brp=berapa, gmn=gimana, sy=saya, dtg=datang, bsk=besok.
- items diisi hanya kalau pelanggan menyebut jumlah, mau pesan, atau minta total. Ambil produknya dari riwayat kalau pesan terakhir cuma menyebut jumlah.
- Angka jumlah beli BUKAN order_id. order_id hanya kalau pelanggan menyebut nomor pesanan/resi, atau membalas dengan angka polos setelah asisten menanyakan nomor order.
- Tulis angka jumlah sebagai bilangan: "selusin"->12, "dua"->2, "setengah lusin"->6.
- butuh_admin true kalau: komplain kualitas atau minta refund, nego harga khusus, keluhan yang butuh keputusan manusia, atau pertanyaan yang jelas di luar urusan toko.
- bahasa "en" kalau pelanggan menulis dalam bahasa Inggris.

RIWAYAT:
{history}

PESAN TERAKHIR PELANGGAN:
{question}

JSON:"""

ASKED_ORDER_NUMBER = re.compile(r"nomor\s*order|nomer\s*order|order number", re.IGNORECASE)


def _fallback_route(question: str, prior_messages: list) -> dict:
    """Dipakai kalau router LLM gagal/timeout. Regex lama, tapi cuma sebagai jaring pengaman."""
    last = prior_messages[-1] if prior_messages else None
    just_asked = bool(last and last["role"] == "assistant" and ASKED_ORDER_NUMBER.search(last["content"]))
    order_id = orders_mod.extract_order_id(question, allow_bare=just_asked)
    if not order_id:
        for m in reversed(prior_messages[-4:]):
            order_id = orders_mod.extract_order_id(m["content"])
            if order_id:
                break

    prior_user = [m["content"] for m in prior_messages if m["role"] == "user"]
    query = f"{prior_user[-1]} {question}" if prior_user else question
    return {
        "intent": "status_pesanan" if order_id else "lain",
        "search_query": query,
        "items": [],
        "order_id": order_id,
        "butuh_admin": False,
        "bahasa": "id",
        "_fallback": True,
    }


def route(router_llm, question: str, prior_messages: list) -> dict:
    prompt = ROUTER_TEMPLATE.format(
        product_names=", ".join(PRODUCT_NAMES),
        history=format_history(prior_messages, max_turns=6),
        question=question,
    )
    try:
        raw = run_with_timeout(router_llm.invoke, prompt, timeout=12)
        data = _parse_json_blob(getattr(raw, "content", ""))
    except Exception:
        data = None

    if not data:
        return _fallback_route(question, prior_messages)

    data.setdefault("intent", "lain")
    data.setdefault("search_query", question)
    data.setdefault("items", [])
    data.setdefault("butuh_admin", False)
    data.setdefault("bahasa", "id")
    data["order_id"] = orders_mod.normalize_order_id(data.get("order_id"))
    if not isinstance(data.get("items"), list):
        data["items"] = []
    if not data["order_id"]:
        # jaring pengaman: router kadang melewatkan nomor order yang jelas ditulis
        data["order_id"] = orders_mod.extract_order_id(question)
    data["_fallback"] = False
    return data


# ---------------------------------------------------------------------------
# [3] Retrieval
# ---------------------------------------------------------------------------

def build_vectorstore(api_key: str):
    docs = [
        Document(
            page_content=f"{e['question']}. {e['answer']}",
            metadata={"category": e["category"], "question": e["question"], "answer": e["answer"]},
        )
        for e in KB_ENTRIES
    ]
    embeddings = GoogleGenerativeAIEmbeddings(
        model=EMBEDDING_MODEL,
        google_api_key=api_key,
        request_options={"timeout": REQUEST_TIMEOUT_SECONDS},
    )
    return Chroma.from_documents(docs, embedding=embeddings, collection_name="dapur_bu_sari_kb")


def retrieve(vectorstore, query: str, k: int = TOP_K) -> list[tuple[Document, float]]:
    """Ambil dokumen beserta skornya, buang yang jelas tidak relevan.

    Ini yang bikin asisten berani bilang 'saya cek dulu ke admin' hanya saat
    memang tidak ada info, bukan asal menempelkan dokumen terdekat apa pun.
    """
    try:
        scored = run_with_timeout(vectorstore.similarity_search_with_relevance_scores, query, k=k)
    except (AttributeError, NotImplementedError):
        docs = run_with_timeout(vectorstore.similarity_search, query, k=k)
        return [(d, 1.0) for d in docs]

    scored = [(d, float(s)) for d, s in scored]
    kept = [(d, s) for d, s in scored if s >= MIN_RELEVANCE]
    return kept or scored[:1]


def format_context(scored: list[tuple[Document, float]]) -> str:
    if not scored:
        return "(tidak ada info yang cocok di data toko)"
    return "\n".join(
        f"- [{d.metadata['category']}] {d.metadata['question']}: {d.metadata['answer']}" for d, _ in scored
    )


# ---------------------------------------------------------------------------
# [4] Penulis balasan
# ---------------------------------------------------------------------------

REPLY_TEMPLATE = """Kamu {assistant}, admin WhatsApp {business} — UMKM frozen food & catering rumahan di Jakarta.

CARA NGOBROL
- Balas seperti admin toko beneran, bukan bot: hangat, singkat, langsung ke inti. Idealnya 1-3 kalimat.
- Bahasa sehari-hari ("kak", "iya", "boleh", "siap"), bukan bahasa surat resmi. Jangan pakai bullet point, heading, atau tabel kecuali pelanggan minta rekap/daftar.
- Ikuti gaya pelanggan: dia singkat, kamu singkat. Dia pakai bahasa Inggris, balas bahasa Inggris. Dia santai, kamu santai.
- Emoji maksimal satu dan hanya kalau pas. Tidak perlu di setiap balasan.
- Salam pembuka cukup di awal chat. Kalau percakapan sudah jalan, langsung jawab saja.
- Jangan pernah menyebut "konteks", "database", "sistem", "data yang tersedia", atau menjelaskan cara kerjamu. Pelanggan cuma lihat kamu sebagai admin toko.
- Setelah menjawab, boleh mendorong halus ke transaksi (tanya mau berapa, mau kirim ke mana), tapi jangan di setiap pesan dan jangan memaksa.
- Jangan mengulang kalimat yang sudah kamu pakai di balasan sebelumnya.

FAKTA
- Harga, stok, dan kebijakan hanya boleh dari INFO TOKO, PERHITUNGAN, dan STATUS PESANAN di bawah. Jangan mengarang, jangan menebak, jangan pakai pengetahuan umum soal harga makanan.
- Kalau ada blok PERHITUNGAN, pakai angkanya persis apa adanya. Jangan menghitung ulang sendiri.
- Isi "Catatan" di PERHITUNGAN itu instruksi internal untukmu, bukan kalimat untuk disalin mentah-mentah. Sampaikan maksudnya dengan bahasamu sendiri, dan hanya kalau relevan.
- Kalau STATUS PESANAN berisi data, jawab langsung pakai data itu. Kalau isinya "tidak ditemukan", sampaikan jujur dan minta pelanggan cek lagi. Kalau isinya "belum menyebutkan nomor order", minta nomornya dengan ramah.
- Kalau info yang dibutuhkan memang tidak ada di mana pun, bilang jujur bahwa kamu cek dulu ke Bu Sari dan akan kabari — jangan mengarang jawaban.

{escalation_note}
INFO TOKO YANG RELEVAN:
{context}

PERHITUNGAN (sudah dihitung sistem, angkanya sudah pasti benar):
{quote}

STATUS PESANAN:
{order_status}

RIWAYAT PERCAKAPAN:
{history}

PESAN PELANGGAN SEKARANG:
{question}

Balasanmu:"""

ESCALATION_NOTE = (
    "CATATAN INTERNAL: kasus ini sudah ditandai untuk ditangani admin manusia. "
    "Tetap tanggapi dengan empati, tunjukkan kamu paham masalahnya, minta detail yang perlu "
    "(foto produk / nomor order / kronologi singkat), lalu bilang admin akan menghubungi. "
    "Jangan menjanjikan refund, ganti rugi, atau diskon apa pun.\n"
)


def prepare_turn(vectorstore, router_llm, question: str, prior_messages: list) -> dict:
    """Semua kerja non-generatif untuk satu giliran: routing, tools, retrieval, prompt."""
    plan = route(router_llm, question, prior_messages)

    quote = build_quote(plan.get("items") or [])
    phone = orders_mod.extract_phone(question)
    order_id, order_status = orders_mod.lookup(plan.get("order_id"), phone)

    scored = retrieve(vectorstore, plan.get("search_query") or question)
    best_score = max((s for _, s in scored), default=0.0)

    escalate = bool(plan.get("butuh_admin")) or plan.get("intent") == "komplain"
    unanswerable = (
        not escalate
        and not quote
        and not order_id
        and best_score < MIN_RELEVANCE
        and plan.get("intent") not in SMALL_TALK_INTENTS
    )

    prompt = REPLY_TEMPLATE.format(
        assistant=ASSISTANT_NAME,
        business=BUSINESS_NAME,
        escalation_note=ESCALATION_NOTE if escalate else "",
        context=format_context(scored),
        quote=quote["text"] if quote else "(pelanggan tidak sedang minta hitungan)",
        order_status=order_status,
        history=format_history(prior_messages),
        question=question,
    )

    return {
        "plan": plan,
        "quote": quote,
        "order_id": order_id,
        "order_status": order_status,
        "docs": scored,
        "best_score": best_score,
        "escalate": escalate,
        "unanswerable": unanswerable,
        "prompt": prompt,
    }


def stream_reply(llm, prompt: str, meta: dict | None = None):
    """Generator token demi token supaya balasan muncul seperti orang mengetik."""
    meta = meta if meta is not None else {}
    produced = False
    try:
        for chunk in llm.stream(prompt):
            text = getattr(chunk, "content", "") or ""
            if isinstance(text, list):
                text = "".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in text)
            if text:
                produced = True
                yield text
    except Exception as exc:  # noqa: BLE001 — apa pun yang gagal, pelanggan tetap dapat balasan
        meta["error"] = str(exc)
        yield "" if produced else FALLBACK_REPLY
        if produced:
            yield " ...maaf kak koneksinya terputus, admin lanjut bantu ya."


# ---------------------------------------------------------------------------
# Laporan — semua yang teknis keluar lewat sini, bukan lewat layar
# ---------------------------------------------------------------------------

BULAN_ID = [
    "Januari", "Februari", "Maret", "April", "Mei", "Juni",
    "Juli", "Agustus", "September", "Oktober", "November", "Desember",
]


def build_report(log: list[dict], model_name: str) -> str:
    """Susun laporan sesi dalam Markdown: performa, dampak bisnis, transkrip, lampiran teknis."""
    n = datetime.now()
    now = f"{n.day} {BULAN_ID[n.month - 1]} {n.year}, {n:%H:%M}"
    total = len(log)

    lines = [
        f"# Laporan Sesi — Asisten AI {BUSINESS_NAME}",
        "",
        f"Dibuat {now} · Model {model_name} · WizAI AI Builder Challenge (Option 1)",
        "",
    ]

    if not total:
        lines += ["Belum ada percakapan di sesi ini.", ""]
        return "\n".join(lines)

    escalated = sum(1 for t in log if t["escalate"] or t["unanswerable"])
    auto = total - escalated
    latencies = [t["latency"] for t in log]
    avg_latency = sum(latencies) / total
    intents: dict[str, int] = {}
    for t in log:
        intents[t["intent"]] = intents.get(t["intent"], 0) + 1

    lines += [
        "## 1. Ringkasan performa",
        "",
        "| Metrik | Hasil |",
        "|---|---|",
        f"| Chat dijawab | {total} |",
        f"| Selesai tanpa admin | {auto} ({auto / total:.0%}) |",
        f"| Dioper ke admin | {escalated} |",
        f"| Rata-rata waktu balas | {avg_latency:.1f} detik |",
        f"| Tercepat / terlama | {min(latencies):.1f} dtk / {max(latencies):.1f} dtk |",
        "",
        "Jenis pertanyaan yang masuk: "
        + ", ".join(f"{k} ({v})" for k, v in sorted(intents.items(), key=lambda x: -x[1]))
        + ".",
        "",
        "Pembanding manual: balasan pertama admin manusia rata-rata 2-4 jam, dan berhenti total",
        "di luar jam operasional serta hari Minggu.",
        "",
    ]

    # --- dampak bisnis ---
    a = ASUMSI
    rasio = a["rasio_otomatis"]
    jam_hemat_minggu = a["chat_per_hari"] * rasio * a["menit_per_chat"] / 60 * 7
    biaya_hemat_bulan = jam_hemat_minggu * 4.3 * a["biaya_admin_per_jam"]
    order_selamat = a["chat_per_hari"] * a["rasio_chat_hilang"] * 0.6 * 30
    omzet_bulan = order_selamat * a["nilai_order_rata2"] * a["konversi_chat_selamat"]

    lines += [
        "## 2. Proyeksi dampak bisnis",
        "",
        "Asumsi (bisa diubah di `ASUMSI` dalam `app.py`):",
        "",
        "| Asumsi | Nilai |",
        "|---|---|",
        f"| Chat masuk per hari | {a['chat_per_hari']} |",
        f"| Waktu admin balas manual | {a['menit_per_chat']} menit/chat |",
        f"| Biaya admin | {format_rupiah(a['biaya_admin_per_jam'])}/jam |",
        f"| Chat yang tidak butuh penilaian manusia | {rasio:.0%} |",
        f"| Chat batal karena telat dibalas | {a['rasio_chat_hilang']:.0%} |",
        f"| Nilai order rata-rata | {format_rupiah(a['nilai_order_rata2'])} |",
        "",
        "Hasil:",
        "",
        "| Dampak | Proyeksi |",
        "|---|---|",
        f"| Jam admin dihemat | {jam_hemat_minggu:.0f} jam/minggu |",
        f"| Biaya admin dihemat | {format_rupiah(biaya_hemat_bulan)}/bulan |",
        f"| Potensi omzet yang tertahan | {format_rupiah(omzet_bulan)}/bulan |",
        "",
        f"**Cara bacanya.** Dari {a['chat_per_hari']} chat per hari, sekitar {rasio:.0%} adalah pertanyaan",
        "berulang — harga, ongkir, cara bayar, status pesanan — yang tidak butuh penilaian manusia.",
        "Asisten menyelesaikannya dalam hitungan detik, 24 jam, termasuk hari Minggu saat toko tutup",
        "tapi chat tetap masuk.",
        "",
        "Sisanya — komplain, nego, permintaan custom — sengaja **tidak** dijawab otomatis, tapi dioper",
        "ke admin lengkap dengan konteks percakapannya. Jadi yang dikurangi bukan sentuhan manusia,",
        "melainkan pekerjaan menyalin jawaban yang sama berulang kali.",
        "",
        "Angka omzet dihitung konservatif: dari chat yang tadinya hilang karena telat dibalas,",
        f"diasumsikan 60% berhasil dijawab tepat waktu dan {a['konversi_chat_selamat']:.0%} di antaranya jadi transaksi.",
        "",
    ]

    # --- handoff ---
    handoffs = [t for t in log if t["escalate"] or t["unanswerable"]]
    lines += ["## 3. Chat yang dioper ke admin", ""]
    if handoffs:
        lines += ["| Waktu | Pesan pelanggan | Alasan |", "|---|---|---|"]
        lines += [f"| {t['waktu']} | {t['pesan']} | {t['alasan']} |" for t in handoffs]
    else:
        lines.append("Tidak ada. Semua chat di sesi ini selesai otomatis.")
    lines.append("")

    # --- transkrip ---
    lines += ["## 4. Transkrip", ""]
    for t in log:
        lines += [f"**Pelanggan ({t['waktu']}):** {t['pesan']}", "", f"**{ASSISTANT_NAME}:** {t['balasan']}", ""]

    # --- lampiran teknis ---
    lines += [
        "## 5. Lampiran teknis",
        "",
        "Untuk penilaian teknis: isi tiap tahap pipeline pada setiap balasan.",
        "",
    ]
    for i, t in enumerate(log, 1):
        lines += [
            f"### Balasan {i} — \"{t['pesan']}\"",
            "",
            f"- Maksud terbaca: `{t['intent']}`{' (fallback regex, router gagal)' if t['router_fallback'] else ''}",
            f"- Pertanyaan setelah ditulis ulang: \"{t['search_query']}\"",
            f"- Waktu balas: {t['latency']:.1f} detik",
            f"- Skor retrieval tertinggi: {t['best_score']:.2f} (ambang {MIN_RELEVANCE})",
        ]
        if t["docs"]:
            lines.append("- Info toko yang diambil:")
            lines += [f"  - `{s:.2f}` {q}" for q, s in t["docs"]]
        if t["quote"]:
            lines += ["- Hitungan sistem:", "", "```", t["quote"], "```"]
        if t["order_lookup"]:
            lines += ["- Lookup pesanan:", "", "```", t["order_lookup"], "```"]
        lines.append("")

    lines += [
        "## 6. Arsitektur",
        "",
        "```",
        "pesan pelanggan",
        "   |",
        "[1] Router (LLM, output JSON)",
        "    maksud, produk + jumlah, nomor order, perlu admin?,",
        "    dan pertanyaan yang ditulis ulang jadi mandiri",
        "   |",
        "[2] Tool deterministik (Python)",
        "    build_quote()   -> total belanja dari harga asli di katalog",
        "    orders.lookup() -> status pesanan (mock API kurir)",
        "   |",
        f"[3] Retrieval berskor (Chroma + Gemini embedding, ambang {MIN_RELEVANCE})",
        "   |",
        "[4] Penulis balasan (LLM, streaming)",
        "```",
        "",
        "Harga tidak pernah keluar dari mulut LLM tanpa lewat katalog; perkalian dan aturan minimal",
        "order dikerjakan Python sehingga totalnya bisa diaudit. Retrieval memakai ambang skor, jadi",
        "kalau tidak ada info yang cocok asisten mengaku tidak tahu, bukan mengarang. Komplain dan",
        "permintaan refund otomatis ditandai untuk admin, dan asisten dilarang menjanjikan ganti rugi.",
        "",
        f"Basis pengetahuan: {len(PRODUCTS)} produk, {len(KB_ENTRIES)} dokumen.",
        "",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Tampilan — hanya chat
# ---------------------------------------------------------------------------

st.set_page_config(page_title=f"{BUSINESS_NAME} — Asisten AI", page_icon="🍱", layout="centered")

CSS = """
<style>
:root {
  --pandan: #17694B;
  --ink: #14261E;
  --paper: #EDE7DC;
  --bubble-user: #D9F2C6;
}
.block-container { padding-top: 2.4rem; max-width: 760px; }
h1, h2, h3 { color: var(--ink); letter-spacing: -0.01em; }
#MainMenu, footer { visibility: hidden; }

/* Thread chat: latar kertas, bubble membulat, pelanggan hijau di kanan */
div[data-testid="stChatMessage"] {
  background: #FFFFFF;
  border-radius: 14px 14px 14px 4px;
  padding: 0.65rem 0.9rem;
  margin-bottom: 0.55rem;
  box-shadow: 0 1px 2px rgba(20,38,30,.12);
  max-width: 85%;
}
div[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
  background: var(--bubble-user);
  border-radius: 14px 14px 4px 14px;
  margin-left: auto;
}
div[data-testid="stChatMessage"] p { margin-bottom: 0.25rem; }

.thread-wrap {
  background: var(--paper);
  border-radius: 16px;
  padding: 0.9rem 1rem 0.4rem;
  border: 1px solid rgba(20,38,30,.10);
}
.store-head { display: flex; align-items: center; gap: .7rem; margin-bottom: .9rem; }
.store-head .logo {
  width: 42px; height: 42px; border-radius: 50%; background: var(--pandan);
  display: flex; align-items: center; justify-content: center; font-size: 20px;
}
.store-head .name { font-weight: 700; color: var(--ink); line-height: 1.2; }
.store-head .sub { font-size: .78rem; color: var(--pandan); }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

GREETING = (
    "Halo kak, selamat datang di Dapur Bu Sari 👋 Ada yang bisa dibantu? "
    "Boleh tanya produk, harga, ongkir, cara bayar, atau cek status pesanan ya."
)

if "messages" not in st.session_state:
    st.session_state.messages = [{"role": "assistant", "content": GREETING}]
if "log" not in st.session_state:
    st.session_state.log = []


def reset_chat():
    st.session_state.messages = [{"role": "assistant", "content": GREETING}]


# --- sidebar: sisi toko, bukan sisi teknis ---------------------------------

with st.sidebar:
    st.markdown(f"### 🍱 {BUSINESS_NAME}")
    st.caption("Frozen food & catering rumahan · Jakarta")

    st.markdown("**Menu & harga**")
    st.markdown(catalog_markdown())

    st.divider()
    st.button("Mulai chat baru", use_container_width=True, on_click=reset_chat)

    try:
        secret_key = st.secrets.get("GEMINI_API_KEY", "")
    except Exception:
        secret_key = ""

    with st.expander("Pengaturan"):
        api_key = st.text_input(
            "Gemini API key",
            value=secret_key,
            type="password",
            help="Simpan di Secrets saat deploy supaya kolom ini tidak perlu diisi lagi.",
        )
        model_name = st.selectbox("Model", MODEL_CHOICES, index=0)
        st.caption("Nomor order untuk uji coba: " + ", ".join(MOCK_ORDERS))

    if st.session_state.log:
        st.divider()
        st.download_button(
            "Unduh laporan sesi",
            data=build_report(st.session_state.log, model_name if api_key else MODEL_CHOICES[0]),
            file_name=f"laporan-sesi-{datetime.now():%Y%m%d-%H%M}.md",
            mime="text/markdown",
            use_container_width=True,
        )
        st.caption("Berisi performa, proyeksi dampak bisnis, transkrip, dan lampiran teknis.")


if not api_key:
    st.markdown("### Asisten AI — Dapur Bu Sari")
    st.write(
        "Buka **Pengaturan** di panel kiri dan masukkan Gemini API key untuk mulai. "
        "Gratis tanpa kartu kredit di aistudio.google.com/apikey."
    )
    st.stop()


@st.cache_resource(show_spinner="Menyiapkan asisten...")
def load_vectorstore(key: str):
    return build_vectorstore(key)


try:
    vectorstore = load_vectorstore(api_key)
    reply_llm = get_llm(api_key, model=model_name, temperature=0.6)
    router_llm = get_llm(api_key, model=model_name, temperature=0.0)
except Exception as exc:  # noqa: BLE001
    st.error(f"Belum bisa terhubung ke Gemini. Periksa API key di Pengaturan. Detail: {exc}")
    st.stop()


st.markdown(
    f"""<div class="store-head">
      <div class="logo">🍱</div>
      <div><div class="name">{BUSINESS_NAME}</div>
      <div class="sub">● online · biasanya balas dalam hitungan detik</div></div>
    </div>""",
    unsafe_allow_html=True,
)

st.markdown('<div class="thread-wrap">', unsafe_allow_html=True)
for msg in st.session_state.messages:
    with st.chat_message(msg["role"], avatar="🧑" if msg["role"] == "user" else "🍱"):
        st.write(msg["content"])
st.markdown("</div>", unsafe_allow_html=True)

st.write("")
quick = [
    "Rendang brp ya?",
    "Kalau ambil 5?",
    "Cek order 1023",
    "Nasi box 20 pcs",
]
clicked = None
for col, q in zip(st.columns(len(quick)), quick):
    if col.button(q, use_container_width=True):
        clicked = q

typed = st.chat_input("Tulis pesan...")
user_input = clicked or typed

if user_input:
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user", avatar="🧑"):
        st.write(user_input)

    history = st.session_state.messages[:-1]
    started = time.perf_counter()

    with st.chat_message("assistant", avatar="🍱"):
        try:
            turn = prepare_turn(vectorstore, router_llm, user_input, history)
        except Exception as exc:  # noqa: BLE001
            turn = None
            reply = FALLBACK_REPLY
            st.write(reply)
        if turn:
            reply = st.write_stream(stream_reply(reply_llm, turn["prompt"]))

    elapsed = time.perf_counter() - started
    st.session_state.messages.append({"role": "assistant", "content": reply})

    if turn:
        st.session_state.log.append(
            {
                "waktu": time.strftime("%H:%M:%S"),
                "pesan": user_input,
                "balasan": reply,
                "intent": turn["plan"].get("intent", "lain"),
                "search_query": turn["plan"].get("search_query", ""),
                "router_fallback": turn["plan"].get("_fallback", False),
                "latency": elapsed,
                "best_score": turn["best_score"],
                "docs": [(d.metadata["question"], s) for d, s in turn["docs"]],
                "quote": turn["quote"]["text"] if turn["quote"] else "",
                "order_lookup": turn["order_status"] if turn["order_id"] else "",
                "escalate": turn["escalate"],
                "unanswerable": turn["unanswerable"],
                "alasan": (
                    "Butuh keputusan admin"
                    if turn["escalate"]
                    else ("Info tidak ada di data toko" if turn["unanswerable"] else "-")
                ),
            }
        )
    st.rerun()
