"""
Katalog + basis pengetahuan Dapur Bu Sari.

Perbedaan penting dari versi awal: harga tidak lagi hanya hidup sebagai teks di
dalam kalimat. Setiap produk punya field `price` yang bisa dihitung Python, jadi
total belanja dihitung deterministik (bukan hasil perkalian ala LLM yang bisa
meleset). Teks KB tetap dibuat otomatis dari data yang sama supaya katalog dan
jawaban chatbot tidak pernah beda versi.
"""

from __future__ import annotations

import difflib
import re

# ---------------------------------------------------------------------------
# Aturan bisnis (dipakai kode DAN dijelaskan ke pelanggan lewat KB)
# ---------------------------------------------------------------------------

FREE_SHIPPING_MIN = 200_000      # gratis ongkir Jabodetabek
COD_MIN = 50_000                 # minimal COD
CATERING_MIN_BOX = 10            # minimal nasi box


PRODUCTS = [
    {
        "sku": "RDG-500",
        "name": "Rendang Beku 500g",
        "aliases": ["rendang", "randang", "rendang sapi", "rendang beku", "beef rendang"],
        "price": 45_000,
        "unit": "pack",
        "min_qty": 1,
        "desc": "Rendang daging sapi masak 8 jam, tahan 1 bulan di freezer. Tinggal panaskan 5 menit.",
    },
    {
        "sku": "AYU-4PC",
        "name": "Ayam Ungkep Bumbu Kuning (4 potong)",
        "aliases": ["ayam ungkep", "ungkep", "ayam kuning", "ayam bumbu kuning", "ayam beku"],
        "price": 38_000,
        "unit": "pack",
        "min_qty": 1,
        "desc": "Ayam ungkep bumbu kuning siap goreng, 4 potong per pack, sudah matang bumbunya.",
    },
    {
        "sku": "RSL-10",
        "name": "Risoles Mayo isi 10",
        "aliases": ["risoles", "risol", "risoles mayo", "risol mayo"],
        "price": 35_000,
        "unit": "box",
        "min_qty": 1,
        "desc": "Risoles isi mayo, telur, dan sosis. 1 box isi 10 pcs, kondisi beku siap goreng.",
    },
    {
        "sku": "DIM-10",
        "name": "Dimsum Ayam isi 10",
        "aliases": ["dimsum", "dim sum", "siomay ayam", "dimsum ayam"],
        "price": 30_000,
        "unit": "box",
        "min_qty": 1,
        "desc": "Dimsum ayam homemade isi 10 pcs, tinggal kukus 10 menit. Sudah termasuk saus sachet.",
    },
    {
        "sku": "NGT-250",
        "name": "Nugget Ayam Homemade 250g",
        "aliases": ["nugget", "naget", "nugget ayam", "chicken nugget"],
        "price": 22_000,
        "unit": "pack",
        "min_qty": 1,
        "desc": "Nugget ayam tanpa pengawet dan tanpa MSG, 250g, cocok untuk stok freezer anak.",
    },
    {
        "sku": "SBI-200",
        "name": "Sambal Ijo Homemade 200g",
        "aliases": ["sambal", "sambal ijo", "sambal hijau", "sambel"],
        "price": 18_000,
        "unit": "jar",
        "min_qty": 1,
        "desc": "Sambal ijo cabai rawit hijau, 200g dalam jar kaca, tahan 2 minggu di kulkas.",
    },
    {
        "sku": "PKT-HEMAT",
        "name": "Paket Frozen Hemat (4 item)",
        "aliases": ["paket hemat", "paket frozen", "bundling", "paket bundling", "paket"],
        "price": 110_000,
        "unit": "paket",
        "min_qty": 1,
        "desc": (
            "Isi 1 rendang 500g + 1 nugget 250g + 1 risoles + 1 sambal ijo. "
            "Normal Rp120.000, jadi Rp110.000 — hemat Rp10.000."
        ),
    },
    {
        "sku": "NBX-AB",
        "name": "Nasi Box Ayam Bakar",
        "aliases": ["nasi box", "nasi kotak", "nasibox", "catering nasi box", "ayam bakar"],
        "price": 28_000,
        "unit": "box",
        "min_qty": CATERING_MIN_BOX,
        "desc": (
            "Nasi box ayam bakar untuk acara/kantor: nasi, ayam bakar, sambal, lalapan, air mineral. "
            f"Minimal order {CATERING_MIN_BOX} box."
        ),
    },
]


POLICIES = [
    {
        "category": "Pengiriman",
        "question": "Ongkos kirim dan area jangkauan",
        "answer": (
            "Jabodetabek: same-day pakai GoSend/GrabExpress, ongkir sesuai jarak by aplikasi "
            "(rata-rata Rp15.000-25.000 untuk Jakarta, Bekasi, dan Depok). "
            "Luar Jabodetabek: JNE atau SiCepat, estimasi 2-3 hari, dikirim Senin-Rabu supaya tidak nginap di gudang pas weekend. "
            f"Belanja minimal {'Rp{:,}'.format(FREE_SHIPPING_MIN).replace(',', '.')} gratis ongkir khusus Jabodetabek."
        ),
    },
    {
        "category": "Pengiriman",
        "question": "Packaging frozen untuk kirim luar kota",
        "answer": (
            "Produk beku dikirim pakai styrofoam box + ice gel, aman sekitar 24-36 jam di perjalanan. "
            "Untuk luar Jabodetabek ada tambahan biaya packaging Rp20.000 per box styrofoam."
        ),
    },
    {
        "category": "Pembayaran",
        "question": "Metode pembayaran yang diterima",
        "answer": (
            "Transfer BCA/Mandiri, QRIS (semua e-wallet), atau COD khusus area Jakarta Selatan-Depok "
            f"dengan minimal belanja {'Rp{:,}'.format(COD_MIN).replace(',', '.')}. "
            "Pembayaran dianggap masuk setelah bukti transfer dikirim ke chat ini."
        ),
    },
    {
        "category": "Operasional",
        "question": "Jam operasional dan waktu proses",
        "answer": (
            "Order diterima setiap hari jam 08.00-20.00, libur hari Minggu. "
            "Order sebelum jam 15.00 diproses hari itu juga, setelah jam 15.00 diproses besok pagi."
        ),
    },
    {
        "category": "Kualitas",
        "question": "Sertifikasi halal, bahan baku, dan alergi",
        "answer": (
            "Semua produk halal, diproduksi rumahan tanpa MSG tambahan dan tanpa pengawet. "
            "Bisa request less-oil atau less-pedas. Produk yang mengandung telur: risoles dan nugget. "
            "Dapur juga mengolah seafood, jadi belum bebas kontaminasi silang untuk alergi berat."
        ),
    },
    {
        "category": "Penyimpanan",
        "question": "Cara simpan dan cara masak produk beku",
        "answer": (
            "Simpan di freezer, tahan 1 bulan. Jangan dibekukan ulang setelah mencair sempurna. "
            "Goreng/kukus langsung dari kondisi beku, tidak perlu thawing kecuali rendang (cukup diamkan 10 menit)."
        ),
    },
    {
        "category": "Catering",
        "question": "Cara order catering atau partai besar",
        "answer": (
            f"Catering nasi box minimal {CATERING_MIN_BOX} box dan booking H-2 sebelum acara. "
            "Di atas 30 box bisa custom menu dan dapat diskon 5%. Tersedia juga prasmanan kecil untuk 50-100 orang, "
            "dibahas via admin karena menunya custom."
        ),
    },
    {
        "category": "Retur",
        "question": "Kebijakan komplain, retur, dan refund",
        "answer": (
            "Kalau ada masalah kualitas, komplain maksimal 24 jam setelah barang diterima disertai foto produk dan resi. "
            "Kalau terbukti dari sisi kami, diganti barang baru atau refund penuh dalam 1x24 jam kerja."
        ),
    },
    {
        "category": "Reseller",
        "question": "Program reseller dan dropship",
        "answer": (
            "Reseller ambil minimal 20 pack campur, dapat harga khusus 15% di bawah harga normal. "
            "Dropship tanpa minimal, tapi harga normal dan nama pengirim tetap bisa diatur atas nama reseller."
        ),
    },
    {
        "category": "Promo",
        "question": "Promo dan bundling yang sedang berjalan",
        "answer": (
            "Paket Frozen Hemat Rp110.000 (hemat Rp10.000). "
            f"Gratis ongkir Jabodetabek untuk belanja minimal {'Rp{:,}'.format(FREE_SHIPPING_MIN).replace(',', '.')}. "
            "Repeat order ke-5 dapat gratis 1 jar sambal ijo."
        ),
    },
]


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------

def format_rupiah(amount: int | float) -> str:
    return "Rp" + f"{int(round(amount)):,}".replace(",", ".")


def _norm(text: str) -> str:
    return re.sub(r"[^a-z0-9 ]", " ", (text or "").lower()).strip()


def product_kb_text(p: dict) -> str:
    return f"{p['desc']} Harga {format_rupiah(p['price'])} per {p['unit']}."


KB_ENTRIES = [
    {"category": "Produk", "question": p["name"], "answer": product_kb_text(p)} for p in PRODUCTS
] + POLICIES


PRODUCT_NAMES = [p["name"] for p in PRODUCTS]


def match_product(query: str) -> dict | None:
    """Cocokkan teks bebas ke satu produk. Toleran typo dan singkatan
    ('risol mayo', 'naget', 'nasi kotak')."""
    q = _norm(query)
    if not q:
        return None

    best = None
    for p in PRODUCTS:
        for alias in [p["name"], *p["aliases"]]:
            na = _norm(alias)
            if not na:
                continue
            if na in q or q in na:
                score = len(na)
                if best is None or score > best[0]:
                    best = (score, p)
    if best:
        return best[1]

    lookup: dict[str, dict] = {}
    for p in PRODUCTS:
        for alias in [p["name"], *p["aliases"]]:
            lookup[_norm(alias)] = p
    for token in [q, *q.split()]:
        close = difflib.get_close_matches(token, list(lookup), n=1, cutoff=0.78)
        if close:
            return lookup[close[0]]
    return None


def build_quote(items: list[dict]) -> dict | None:
    """Hitung total belanja secara deterministik.

    items: [{"produk": "rendang", "qty": 3}, ...]
    Mengembalikan dict berisi rincian, total, catatan aturan bisnis, dan blok
    teks siap tempel ke prompt. None kalau tidak ada satu pun item yang cocok.
    """
    lines, notes, unknown = [], [], []
    total = 0

    for item in items or []:
        raw_name = str(item.get("produk") or item.get("name") or "").strip()
        try:
            qty = int(item.get("qty") or 1)
        except (TypeError, ValueError):
            qty = 1
        qty = max(qty, 1)

        product = match_product(raw_name)
        if not product:
            if raw_name:
                unknown.append(raw_name)
            continue

        subtotal = product["price"] * qty
        total += subtotal
        lines.append(
            f"{qty} {product['unit']} {product['name']} x {format_rupiah(product['price'])} "
            f"= {format_rupiah(subtotal)}"
        )
        if qty < product["min_qty"]:
            notes.append(
                f"{product['name']} minimal order {product['min_qty']} {product['unit']} "
                f"(pelanggan baru minta {qty}) — sampaikan dengan ramah."
            )
        if product["sku"] == "NBX-AB" and qty > 30:
            notes.append("Order nasi box di atas 30 box: berhak diskon 5% dan bisa custom menu.")

    if not lines:
        return None

    if total >= FREE_SHIPPING_MIN:
        notes.append(f"Total sudah lewat {format_rupiah(FREE_SHIPPING_MIN)} — gratis ongkir Jabodetabek.")
    else:
        kurang = FREE_SHIPPING_MIN - total
        notes.append(
            f"Kurang {format_rupiah(kurang)} lagi untuk gratis ongkir Jabodetabek "
            "— boleh ditawarkan, tapi jangan memaksa."
        )
    if total < COD_MIN:
        notes.append(f"Total di bawah {format_rupiah(COD_MIN)}, jadi belum bisa COD.")
    if unknown:
        notes.append("Produk yang tidak ada di katalog: " + ", ".join(unknown) + ".")

    text = "\n".join(lines) + f"\nTOTAL: {format_rupiah(total)}"
    if notes:
        text += "\nCatatan: " + " ".join(notes)

    return {"lines": lines, "total": total, "notes": notes, "unknown": unknown, "text": text}


def catalog_markdown() -> str:
    rows = [f"**{p['name']}** — {format_rupiah(p['price'])}/{p['unit']}" for p in PRODUCTS]
    return "  \n".join(rows)
