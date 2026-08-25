"""
Simulasi sistem tracking pesanan Dapur Bu Sari.

Di production modul ini diganti panggilan ke API kurir (JNE, SiCepat, GoSend,
GrabExpress semuanya punya endpoint tracking by resi/order id) atau ke tabel
orders di database toko. Bentuk return-nya sengaja dibuat sama supaya penggantian
cuma menyentuh file ini, tidak menyentuh logika asisten.
"""

from __future__ import annotations

import re

MOCK_ORDERS: dict[str, dict] = {
    "1023": {
        "status": "Sedang dikirim",
        "courier": "GoSend",
        "phone": "081234567890",
        "items": "2 pack Rendang Beku 500g, 1 box Risoles Mayo",
        "total": 125_000,
        "payment": "Lunas (transfer BCA)",
        "last_update": "Hari ini, 10:32 — kurir sedang dalam perjalanan ke alamat tujuan",
        "eta": "Hari ini, sebelum jam 14:00",
    },
    "1044": {
        "status": "Diproses di dapur",
        "courier": "-",
        "phone": "081298765432",
        "items": "1 Paket Frozen Hemat",
        "total": 110_000,
        "payment": "Lunas (QRIS)",
        "last_update": "Hari ini, 08:15 — pesanan sedang disiapkan",
        "eta": "Dijemput kurir sore ini sekitar jam 16:00",
    },
    "1091": {
        "status": "Terkirim",
        "courier": "JNE",
        "phone": "085711122233",
        "items": "3 pack Nugget Ayam, 2 jar Sambal Ijo",
        "total": 102_000,
        "payment": "Lunas (transfer Mandiri)",
        "last_update": "Kemarin, 16:40 — paket diterima di alamat tujuan atas nama Dewi",
        "eta": "Sudah sampai",
    },
    "1102": {
        "status": "Menunggu pembayaran",
        "courier": "-",
        "phone": "081377788899",
        "items": "20 box Nasi Box Ayam Bakar (acara kantor)",
        "total": 560_000,
        "payment": "Belum dibayar — invoice dikirim kemarin 19:10",
        "last_update": "Hari ini, 09:00 — pesanan ditahan sampai pembayaran masuk",
        "eta": "Bisa dikirim H+1 setelah pembayaran",
    },
    "1110": {
        "status": "Dibatalkan",
        "courier": "-",
        "phone": "081455566677",
        "items": "1 box Dimsum Ayam",
        "total": 30_000,
        "payment": "Refund selesai 2 hari lalu",
        "last_update": "3 hari lalu, 11:20 — dibatalkan atas permintaan pelanggan",
        "eta": "-",
    },
}

# 'no order 1023', 'order#1023', 'DBS-1023', 'resi 1023', 'dbs1023'
ORDER_ID_PATTERN = re.compile(
    r"(?:no\.?\s*order|nomor\s*order|nomer\s*order|order|orderan|resi|invoice|dbs)[\s:#\-]*(\d{3,6})",
    re.IGNORECASE,
)
PHONE_PATTERN = re.compile(r"(?:\+?62|0)8\d{7,11}")


def normalize_order_id(raw: str | None) -> str | None:
    if not raw:
        return None
    digits = re.sub(r"\D", "", str(raw))
    return digits or None


def extract_order_id(text: str, allow_bare: bool = False) -> str | None:
    """Ambil nomor order dari teks bebas.

    Butuh kata kunci ('order', 'resi', 'DBS') supaya 'beli 5 rendang' tidak
    pernah dibaca sebagai nomor order. `allow_bare=True` dipakai hanya kalau
    asisten memang baru saja menanyakan nomor order, jadi balasan '1044'
    dihitung sebagai jawaban.
    """
    match = ORDER_ID_PATTERN.search(text or "")
    if match:
        return match.group(1)
    if allow_bare:
        runs = re.findall(r"\b\d{3,6}\b", text or "")
        if len(runs) == 1:
            sisa = re.sub(r"\b\d{3,6}\b", "", text or "").strip()
            if len(sisa) <= 15:
                return runs[0]
    return None


def extract_phone(text: str) -> str | None:
    match = PHONE_PATTERN.search((text or "").replace(" ", "").replace("-", ""))
    if not match:
        return None
    phone = match.group(0)
    if phone.startswith("+62"):
        phone = "0" + phone[3:]
    elif phone.startswith("62"):
        phone = "0" + phone[2:]
    return phone


def get_order(order_id: str | None) -> dict | None:
    return MOCK_ORDERS.get(normalize_order_id(order_id) or "")


def find_orders_by_phone(phone: str | None) -> list[tuple[str, dict]]:
    if not phone:
        return []
    return [(oid, o) for oid, o in MOCK_ORDERS.items() if o.get("phone") == phone]


def format_order(order_id: str, order: dict) -> str:
    total = "Rp" + f"{order['total']:,}".replace(",", ".")
    return (
        f"Nomor Order: DBS-{order_id}\n"
        f"Status: {order['status']}\n"
        f"Isi pesanan: {order['items']}\n"
        f"Total: {total}\n"
        f"Pembayaran: {order['payment']}\n"
        f"Kurir: {order['courier']}\n"
        f"Update terakhir: {order['last_update']}\n"
        f"Estimasi tiba: {order['eta']}"
    )


def get_order_status_text(order_id: str | None) -> str | None:
    """Blok status siap tempel ke prompt, atau None kalau order tidak ada."""
    oid = normalize_order_id(order_id)
    order = MOCK_ORDERS.get(oid or "")
    if not order:
        return None
    return format_order(oid, order)


def lookup(order_id: str | None = None, phone: str | None = None) -> tuple[str | None, str]:
    """Cari status pesanan lewat nomor order, kalau kosong coba lewat nomor HP.

    Return: (order_id_yang_ketemu_atau_None, teks_untuk_prompt)
    """
    if order_id:
        text = get_order_status_text(order_id)
        if text:
            return normalize_order_id(order_id), text
        return None, (
            f"Nomor order {order_id} tidak ditemukan di sistem. "
            "Minta pelanggan cek lagi nomornya, atau tawarkan cek pakai nomor HP yang dipakai saat order."
        )

    matches = find_orders_by_phone(phone) if phone else []
    if len(matches) == 1:
        oid, order = matches[0]
        return oid, format_order(oid, order)
    if len(matches) > 1:
        ringkas = "; ".join(f"DBS-{oid} ({o['status']})" for oid, o in matches)
        return None, f"Nomor HP ini punya beberapa pesanan: {ringkas}. Tanyakan yang mana yang dimaksud."

    return None, "(pelanggan belum menyebutkan nomor order)"
